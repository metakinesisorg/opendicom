// Pure Core WGSL WebGPU Compute Kernels for 16-Channel 18-Class 3D Dilated MeshNet
// Feature layout: voxel-interleaved packed f16 (8 u32 per voxel = 16 channels via pack2x16float/unpack2x16float).
// Zero f16 extension required; 100% Tint/Metal/Vulkan/DXC compliant.

struct MeshNetParams {
  dimD: u32,
  dimH: u32,
  dimW: u32,
  totalVoxels: u32,
  dilation: u32,
  numChunks: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> params: MeshNetParams;
@group(0) @binding(1) var<storage, read> inScalar: array<f32>;
@group(0) @binding(2) var<storage, read> weights0: array<f32>;
@group(0) @binding(3) var<storage, read_write> featDst: array<u32>;
@group(0) @binding(4) var<storage, read> featSrc: array<u32>;
@group(0) @binding(5) var<storage, read> weightsHidden: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> partialStats: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> chanStats: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> gnAffine: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read> clsWeights: array<f32>;
@group(0) @binding(10) var<storage, read_write> outLabels: array<u32>;
@group(0) @binding(11) var<storage, read_write> outSoftPost: array<u32>;
@group(0) @binding(12) var<storage, read_write> outEmbedA: array<u32>;
@group(0) @binding(13) var<storage, read_write> outEmbedB: array<u32>;

var<workgroup> shCount2: array<f32, 256>;
var<workgroup> shMean2: array<vec2<f32>, 256>;
var<workgroup> shM2Pair: array<vec2<f32>, 256>;

var<workgroup> shCount1: array<f32, 256>;
var<workgroup> shMean1: array<f32, 256>;
var<workgroup> shM2Scalar: array<f32, 256>;

fn packPair(a: f32, b: f32) -> u32 {
  let clamped = clamp(vec2<f32>(a, b), vec2<f32>(-65000.0), vec2<f32>(65000.0));
  return pack2x16float(clamped);
}

fn gelu(x: f32) -> f32 {
  let arg = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -15.0, 15.0);
  return 0.5 * x * (1.0 + tanh(arg));
}

// ============================================================================
// 1. Layer 0: 1-channel -> 16-channel 3x3x3 Conv3d (dilation = 1, padding = 1)
//    weights0 repacked on host as [kIdx (0..26), oc (0..15)] = 432 floats.
// ============================================================================
@compute @workgroup_size(8, 4, 2)
fn conv0(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = gid.x;
  let h = gid.y;
  let d = gid.z;
  if (w >= params.dimW || h >= params.dimH || d >= params.dimD) {
    return;
  }

  let dimDi = i32(params.dimD);
  let dimHi = i32(params.dimH);
  let dimWi = i32(params.dimW);
  let dil = i32(params.dilation);

  var acc: array<f32, 16>;
  for (var c: u32 = 0u; c < 16u; c = c + 1u) {
    acc[c] = 0.0;
  }

  for (var kd: i32 = -1; kd <= 1; kd = kd + 1) {
    let nd = i32(d) + kd * dil;
    if (nd < 0 || nd >= dimDi) {
      continue;
    }
    let dBase = u32(nd) * params.dimH;
    let kBaseD = u32(kd + 1) * 9u;

    for (var kh: i32 = -1; kh <= 1; kh = kh + 1) {
      let nh = i32(h) + kh * dil;
      if (nh < 0 || nh >= dimHi) {
        continue;
      }
      let dhBase = (dBase + u32(nh)) * params.dimW;
      let kBaseDH = kBaseD + u32(kh + 1) * 3u;

      for (var kw: i32 = -1; kw <= 1; kw = kw + 1) {
        let nw = i32(w) + kw * dil;
        if (nw < 0 || nw >= dimWi) {
          continue;
        }
        let nVox = dhBase + u32(nw);
        let sval = inScalar[nVox];
        let wBase = (kBaseDH + u32(kw + 1)) * 16u;

        for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
          acc[oc] = acc[oc] + sval * weights0[wBase + oc];
        }
      }
    }
  }

  let voxIdx = (d * params.dimH + h) * params.dimW + w;
  let outBase = voxIdx * 8u;
  featDst[outBase + 0u] = packPair(acc[0], acc[1]);
  featDst[outBase + 1u] = packPair(acc[2], acc[3]);
  featDst[outBase + 2u] = packPair(acc[4], acc[5]);
  featDst[outBase + 3u] = packPair(acc[6], acc[7]);
  featDst[outBase + 4u] = packPair(acc[8], acc[9]);
  featDst[outBase + 5u] = packPair(acc[10], acc[11]);
  featDst[outBase + 6u] = packPair(acc[12], acc[13]);
  featDst[outBase + 7u] = packPair(acc[14], acc[15]);
}

// ============================================================================
// 2. Hidden Layers 1..12: 16-channel -> 16-channel dilated 3x3x3 Conv3d
//    weightsHidden repacked on host as [kIdx (0..26), oc (0..15), icPair (0..7)]
//    (3456 vec2<f32> = 27.6 KB, stays resident in L1 cache).
// ============================================================================
@compute @workgroup_size(8, 4, 2)
fn convHidden(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = gid.x;
  let h = gid.y;
  let d = gid.z;
  if (w >= params.dimW || h >= params.dimH || d >= params.dimD) {
    return;
  }

  let dimDi = i32(params.dimD);
  let dimHi = i32(params.dimH);
  let dimWi = i32(params.dimW);
  let dil = i32(params.dilation);

  var acc: array<f32, 16>;
  for (var c: u32 = 0u; c < 16u; c = c + 1u) {
    acc[c] = 0.0;
  }

  for (var kd: i32 = -1; kd <= 1; kd = kd + 1) {
    let nd = i32(d) + kd * dil;
    if (nd < 0 || nd >= dimDi) {
      continue;
    }
    let dBase = u32(nd) * params.dimH;
    let kBaseD = u32(kd + 1) * 9u;

    for (var kh: i32 = -1; kh <= 1; kh = kh + 1) {
      let nh = i32(h) + kh * dil;
      if (nh < 0 || nh >= dimHi) {
        continue;
      }
      let dhBase = (dBase + u32(nh)) * params.dimW;
      let kBaseDH = kBaseD + u32(kh + 1) * 3u;

      for (var kw: i32 = -1; kw <= 1; kw = kw + 1) {
        let nw = i32(w) + kw * dil;
        if (nw < 0 || nw >= dimWi) {
          continue;
        }
        let nVox = dhBase + u32(nw);
        let nBase = nVox * 8u;

        let x0 = unpack2x16float(featSrc[nBase + 0u]);
        let x1 = unpack2x16float(featSrc[nBase + 1u]);
        let x2 = unpack2x16float(featSrc[nBase + 2u]);
        let x3 = unpack2x16float(featSrc[nBase + 3u]);
        let x4 = unpack2x16float(featSrc[nBase + 4u]);
        let x5 = unpack2x16float(featSrc[nBase + 5u]);
        let x6 = unpack2x16float(featSrc[nBase + 6u]);
        let x7 = unpack2x16float(featSrc[nBase + 7u]);

        let kWeightBase = (kBaseDH + u32(kw + 1)) * 128u;
        for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
          let wBase = kWeightBase + oc * 8u;
          var s = acc[oc];
          s = s + dot(x0, weightsHidden[wBase + 0u]);
          s = s + dot(x1, weightsHidden[wBase + 1u]);
          s = s + dot(x2, weightsHidden[wBase + 2u]);
          s = s + dot(x3, weightsHidden[wBase + 3u]);
          s = s + dot(x4, weightsHidden[wBase + 4u]);
          s = s + dot(x5, weightsHidden[wBase + 5u]);
          s = s + dot(x6, weightsHidden[wBase + 6u]);
          s = s + dot(x7, weightsHidden[wBase + 7u]);
          acc[oc] = s;
        }
      }
    }
  }

  let voxIdx = (d * params.dimH + h) * params.dimW + w;
  let outBase = voxIdx * 8u;
  featDst[outBase + 0u] = packPair(acc[0], acc[1]);
  featDst[outBase + 1u] = packPair(acc[2], acc[3]);
  featDst[outBase + 2u] = packPair(acc[4], acc[5]);
  featDst[outBase + 3u] = packPair(acc[6], acc[7]);
  featDst[outBase + 4u] = packPair(acc[8], acc[9]);
  featDst[outBase + 5u] = packPair(acc[10], acc[11]);
  featDst[outBase + 6u] = packPair(acc[12], acc[13]);
  featDst[outBase + 7u] = packPair(acc[14], acc[15]);
}

// ============================================================================
// 3a. GroupNorm Stage 1: Per-channel Welford/Chan reduction over chunks
//     Dispatch: (numChunks, 8, 1) where wgId.y = channel pair p in 0..7.
//     Zero CPU readback, immune to catastrophic cancellation in f32.
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn reduceStats(
  @builtin(local_invocation_id) lidVec: vec3<u32>,
  @builtin(workgroup_id) wgId: vec3<u32>,
) {
  let lid = lidVec.x;
  let chunkIdx = wgId.x;
  let pairIdx = wgId.y;
  let numChunks = params.numChunks;
  let totalVoxels = params.totalVoxels;
  let gridStride = numChunks * 256u;

  var cnt: f32 = 0.0;
  var mean = vec2<f32>(0.0, 0.0);
  var m2 = vec2<f32>(0.0, 0.0);

  var vox = chunkIdx * 256u + lid;
  loop {
    if (vox >= totalVoxels) {
      break;
    }
    let vals = unpack2x16float(featSrc[vox * 8u + pairIdx]);
    cnt = cnt + 1.0;
    let delta = vals - mean;
    mean = mean + delta / cnt;
    let delta2 = vals - mean;
    m2 = m2 + delta * delta2;
    vox = vox + gridStride;
  }

  shCount2[lid] = cnt;
  shMean2[lid] = mean;
  shM2Pair[lid] = m2;
  workgroupBarrier();

  var stride: u32 = 128u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (lid < stride) {
      let other = lid + stride;
      let nA = shCount2[lid];
      let nB = shCount2[other];
      if (nB > 0.0) {
        if (nA <= 0.0) {
          shCount2[lid] = nB;
          shMean2[lid] = shMean2[other];
          shM2Pair[lid] = shM2Pair[other];
        } else {
          let nAB = nA + nB;
          let mA = shMean2[lid];
          let mB = shMean2[other];
          let delta = mB - mA;
          shMean2[lid] = mA + delta * (nB / nAB);
          shM2Pair[lid] = shM2Pair[lid] + shM2Pair[other] + delta * delta * ((nA * nB) / nAB);
          shCount2[lid] = nAB;
        }
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (lid == 0u) {
    let c0 = pairIdx * 2u;
    let c1 = c0 + 1u;
    let totalN = shCount2[0];
    let finalM = shMean2[0];
    let finalM2 = shM2Pair[0];
    partialStats[c0 * numChunks + chunkIdx] = vec4<f32>(totalN, finalM.x, finalM2.x, 0.0);
    partialStats[c1 * numChunks + chunkIdx] = vec4<f32>(totalN, finalM.y, finalM2.y, 0.0);
  }
}

// ============================================================================
// 3b. GroupNorm Stage 2: Finalize per-channel mean & invStd on GPU
//     Dispatch: (16, 1, 1) where wgId.x = channel c in 0..15.
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn finalizeStats(
  @builtin(local_invocation_id) lidVec: vec3<u32>,
  @builtin(workgroup_id) wgId: vec3<u32>,
) {
  let lid = lidVec.x;
  let chanIdx = wgId.x;
  let numChunks = params.numChunks;

  if (lid < numChunks) {
    let st = partialStats[chanIdx * numChunks + lid];
    shCount1[lid] = st.x;
    shMean1[lid] = st.y;
    shM2Scalar[lid] = st.z;
  } else {
    shCount1[lid] = 0.0;
    shMean1[lid] = 0.0;
    shM2Scalar[lid] = 0.0;
  }
  workgroupBarrier();

  var stride: u32 = 128u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (lid < stride) {
      let other = lid + stride;
      let nA = shCount1[lid];
      let nB = shCount1[other];
      if (nB > 0.0) {
        if (nA <= 0.0) {
          shCount1[lid] = nB;
          shMean1[lid] = shMean1[other];
          shM2Scalar[lid] = shM2Scalar[other];
        } else {
          let nAB = nA + nB;
          let mA = shMean1[lid];
          let mB = shMean1[other];
          let delta = mB - mA;
          shMean1[lid] = mA + delta * (nB / nAB);
          shM2Scalar[lid] = shM2Scalar[lid] + shM2Scalar[other] + delta * delta * ((nA * nB) / nAB);
          shCount1[lid] = nAB;
        }
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (lid == 0u) {
    let totalN = max(shCount1[0], 1.0);
    let mean = shMean1[0];
    let variance = max(shM2Scalar[0] / totalN, 0.0);
    let invStd = inverseSqrt(variance + 1e-5);
    chanStats[chanIdx] = vec4<f32>(mean, invStd, variance, totalN);
  }
}

// ============================================================================
// 3c. GroupNorm (num_groups = 16, affine) + GELU in-place on featDst
// ============================================================================
@compute @workgroup_size(8, 4, 2)
fn groupNormGelu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = gid.x;
  let h = gid.y;
  let d = gid.z;
  if (w >= params.dimW || h >= params.dimH || d >= params.dimD) {
    return;
  }

  let voxIdx = (d * params.dimH + h) * params.dimW + w;
  let base = voxIdx * 8u;

  for (var p: u32 = 0u; p < 8u; p = p + 1u) {
    let c0 = p * 2u;
    let c1 = c0 + 1u;
    let pair = unpack2x16float(featDst[base + p]);

    let st0 = chanStats[c0];
    let af0 = gnAffine[c0];
    let y0 = gelu(((pair.x - st0.x) * st0.y) * af0.x + af0.y);

    let st1 = chanStats[c1];
    let af1 = gnAffine[c1];
    let y1 = gelu(((pair.y - st1.x) * st1.y) * af1.x + af1.y);

    featDst[base + p] = packPair(y0, y1);
  }
}

// ============================================================================
// 4. Final 1x1x1 Classifier + Argmax + 4-Channel Soft Posteriors (18 classes)
//    clsWeights: [0..287] = model.39.weight [18, 16], [288..305] = model.39.bias [18].
//    Writes discrete argmax to outLabels[voxIdx] and packed RGBA8UNORM biological
//    brain tissue spectrum (Cortex, White Matter, Ventricles/CSF, Subcortical) to outSoftPost[voxIdx].
// ============================================================================
@compute @workgroup_size(8, 4, 2)
fn classifyArgmax(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = gid.x;
  let h = gid.y;
  let d = gid.z;
  if (w >= params.dimW || h >= params.dimH || d >= params.dimD) {
    return;
  }

  let voxIdx = (d * params.dimH + h) * params.dimW + w;
  let base = voxIdx * 8u;

  let x0 = unpack2x16float(featSrc[base + 0u]);
  let x1 = unpack2x16float(featSrc[base + 1u]);
  let x2 = unpack2x16float(featSrc[base + 2u]);
  let x3 = unpack2x16float(featSrc[base + 3u]);
  let x4 = unpack2x16float(featSrc[base + 4u]);
  let x5 = unpack2x16float(featSrc[base + 5u]);
  let x6 = unpack2x16float(featSrc[base + 6u]);
  let x7 = unpack2x16float(featSrc[base + 7u]);

  var logits: array<f32, 18>;
  var bestCls: u32 = 0u;
  var bestLogit: f32 = -1e30;

  for (var cls: u32 = 0u; cls < 18u; cls = cls + 1u) {
    let wOff = cls * 16u;
    var logit = clsWeights[288u + cls];
    logit = logit + x0.x * clsWeights[wOff + 0u] + x0.y * clsWeights[wOff + 1u];
    logit = logit + x1.x * clsWeights[wOff + 2u] + x1.y * clsWeights[wOff + 3u];
    logit = logit + x2.x * clsWeights[wOff + 4u] + x2.y * clsWeights[wOff + 5u];
    logit = logit + x3.x * clsWeights[wOff + 6u] + x3.y * clsWeights[wOff + 7u];
    logit = logit + x4.x * clsWeights[wOff + 8u] + x4.y * clsWeights[wOff + 9u];
    logit = logit + x5.x * clsWeights[wOff + 10u] + x5.y * clsWeights[wOff + 11u];
    logit = logit + x6.x * clsWeights[wOff + 12u] + x6.y * clsWeights[wOff + 13u];
    logit = logit + x7.x * clsWeights[wOff + 14u] + x7.y * clsWeights[wOff + 15u];

    logits[cls] = logit;
    if (logit > bestLogit) {
      bestLogit = logit;
      bestCls = cls;
    }
  }

  outLabels[voxIdx] = bestCls;

  // Numerically stable softmax over all 18 classes
  var exps: array<f32, 18>;
  var sumExp: f32 = 0.0;
  for (var cls: u32 = 0u; cls < 18u; cls = cls + 1u) {
    let e = exp(max(logits[cls] - bestLogit, -80.0));
    exps[cls] = e;
    sumExp = sumExp + e;
  }
  let invSum = 1.0 / max(sumExp, 1e-12);

  // Aggregate 4 continuous biological brain tissue spectra:
  //   R: Cortex      = p[2] (Cerebral Cortex) + p[6] (Cerebellum Cortex)
  //   G: WhiteMatter = p[1] (Cerebral WM) + p[5] (Cerebellum WM)
  //   B: Ventricles  = p[3] + p[4] + p[11] + p[12] (Lat + InfLat + 3rd + 4th)
  //   A: Subcortical = p[7..10] + p[13..17] (Thalamus, BG, Stem, Hippo, Amygdala, Accumbens, Ventral DC)
  let pCortex = (exps[2] + exps[6]) * invSum;
  let pWhiteMatter = (exps[1] + exps[5]) * invSum;
  let pCsfVent = (exps[3] + exps[4] + exps[11] + exps[12]) * invSum;
  let pSubcortical = (
    exps[7] + exps[8] + exps[9] + exps[10] +
    exps[13] + exps[14] + exps[15] + exps[16] + exps[17]
  ) * invSum;

  let softVec = clamp(
    vec4<f32>(pCortex, pWhiteMatter, pCsfVent, pSubcortical),
    vec4<f32>(0.0),
    vec4<f32>(1.0),
  );
  outSoftPost[voxIdx] = pack4x8unorm(softVec);
}

// ============================================================================
// 5. Layer-13 8-Channel Neural Embedding Extractor (2x Downsampled)
//    Averages 2x2x2 blocks from Layer-13 16-channel feature buffer (featSrc),
//    projects 16ch -> 8 orthonormal zero-DC components, L2-normalizes onto S^7,
//    and packs [-1, 1] -> [0, 1] into outEmbedA (e0..e3) & outEmbedB (e4..e7).
// ============================================================================
@compute @workgroup_size(4, 4, 4)
fn extractEmbeddings(@builtin(global_invocation_id) gid: vec3<u32>) {
  let embedD = (params.dimD + 1u) >> 1u;
  let embedH = (params.dimH + 1u) >> 1u;
  let embedW = (params.dimW + 1u) >> 1u;

  let ew = gid.x;
  let eh = gid.y;
  let ed = gid.z;
  if (ew >= embedW || eh >= embedH || ed >= embedD) {
    return;
  }

  let d0 = ed * 2u;
  let h0 = eh * 2u;
  let w0 = ew * 2u;
  let d1 = min(d0 + 1u, params.dimD - 1u);
  let h1 = min(h0 + 1u, params.dimH - 1u);
  let w1 = min(w0 + 1u, params.dimW - 1u);

  var a0 = vec2<f32>(0.0, 0.0);
  var a1 = vec2<f32>(0.0, 0.0);
  var a2 = vec2<f32>(0.0, 0.0);
  var a3 = vec2<f32>(0.0, 0.0);
  var a4 = vec2<f32>(0.0, 0.0);
  var a5 = vec2<f32>(0.0, 0.0);
  var a6 = vec2<f32>(0.0, 0.0);
  var a7 = vec2<f32>(0.0, 0.0);

  for (var dd: u32 = 0u; dd < 2u; dd = dd + 1u) {
    let nd = select(d0, d1, (dd == 1u));
    let dBase = nd * params.dimH;
    for (var hh: u32 = 0u; hh < 2u; hh = hh + 1u) {
      let nh = select(h0, h1, (hh == 1u));
      let dhBase = (dBase + nh) * params.dimW;
      for (var ww: u32 = 0u; ww < 2u; ww = ww + 1u) {
        let nw = select(w0, w1, (ww == 1u));
        let sBase = (dhBase + nw) * 8u;
        a0 = a0 + unpack2x16float(featSrc[sBase + 0u]);
        a1 = a1 + unpack2x16float(featSrc[sBase + 1u]);
        a2 = a2 + unpack2x16float(featSrc[sBase + 2u]);
        a3 = a3 + unpack2x16float(featSrc[sBase + 3u]);
        a4 = a4 + unpack2x16float(featSrc[sBase + 4u]);
        a5 = a5 + unpack2x16float(featSrc[sBase + 5u]);
        a6 = a6 + unpack2x16float(featSrc[sBase + 6u]);
        a7 = a7 + unpack2x16float(featSrc[sBase + 7u]);
      }
    }
  }

  // Average over the 8 block samples (scale factor cancels in L2-normalization,
  // but keeps intermediate magnitudes well-conditioned).
  a0 = a0 * 0.125;
  a1 = a1 * 0.125;
  a2 = a2 * 0.125;
  a3 = a3 * 0.125;
  a4 = a4 * 0.125;
  a5 = a5 * 0.125;
  a6 = a6 * 0.125;
  a7 = a7 * 0.125;

  // Orthonormal zero-DC projection from 16ch -> 8ch across disjoint 4-channel quads
  let e0 = (a0.x - a0.y + a4.x - a4.y) * 0.5;
  let e1 = (a0.x + a0.y - a4.x - a4.y) * 0.5;
  let e2 = (a1.x - a1.y + a5.x - a5.y) * 0.5;
  let e3 = (a1.x + a1.y - a5.x - a5.y) * 0.5;
  let e4 = (a2.x - a2.y + a6.x - a6.y) * 0.5;
  let e5 = (a2.x + a2.y - a6.x - a6.y) * 0.5;
  let e6 = (a3.x - a3.y + a7.x - a7.y) * 0.5;
  let e7 = (a3.x + a3.y - a7.x - a7.y) * 0.5;

  let vA = vec4<f32>(e0, e1, e2, e3);
  let vB = vec4<f32>(e4, e5, e6, e7);
  let normSq = dot(vA, vA) + dot(vB, vB);
  let invNorm = select(0.0, inverseSqrt(max(normSq, 1e-8)), (normSq > 1e-8));

  let uA = clamp((vA * invNorm) * 0.5 + vec4<f32>(0.5), vec4<f32>(0.0), vec4<f32>(1.0));
  let uB = clamp((vB * invNorm) * 0.5 + vec4<f32>(0.5), vec4<f32>(0.0), vec4<f32>(1.0));

  let eIdx = (ed * embedH + eh) * embedW + ew;
  outEmbedA[eIdx] = pack4x8unorm(uA);
  outEmbedB[eIdx] = pack4x8unorm(uB);
}
