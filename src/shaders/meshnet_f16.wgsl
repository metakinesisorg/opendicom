// Native WebGPU shader-f16 Fast Path for MeshNet-18 Dilated 3x3x3 Conv3D Hidden Layers
// Bit-for-bit buffer-compatible with meshnet.wgsl's packed 16-channel feature buffers
// (4 vec4<f16> == 8 u32 packed f16 = 32 bytes/voxel), halving weight memory traffic
// and unlocking native 4-wide FP16 SIMD FMA on Apple Silicon, RTX, and RDNA GPUs.

enable f16;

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
@group(0) @binding(3) var<storage, read_write> featDst: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> featSrc: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read> weightsHiddenF16: array<vec4<f16>>;

@compute @workgroup_size(8, 4, 2)
fn convHiddenF16(@builtin(global_invocation_id) gid: vec3<u32>) {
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
        let nBase = nVox * 4u;

        let x0 = featSrc[nBase + 0u];
        let x1 = featSrc[nBase + 1u];
        let x2 = featSrc[nBase + 2u];
        let x3 = featSrc[nBase + 3u];

        // weightsHiddenF16 layout: [kIdx (0..26), oc (0..15), icQuad (0..3)] -> 64 vec4<f16> per tap (13.8 KB total)
        let kWeightBase = (kBaseDH + u32(kw + 1)) * 64u;
        for (var oc: u32 = 0u; oc < 16u; oc = oc + 1u) {
          let wBase = kWeightBase + oc * 4u;
          let sumH: f16 =
            dot(x0, weightsHiddenF16[wBase + 0u]) +
            dot(x1, weightsHiddenF16[wBase + 1u]) +
            dot(x2, weightsHiddenF16[wBase + 2u]) +
            dot(x3, weightsHiddenF16[wBase + 3u]);
          acc[oc] = acc[oc] + f32(sumH);
        }
      }
    }
  }

  let voxIdx = (d * params.dimH + h) * params.dimW + w;
  let outBase = voxIdx * 4u;
  featDst[outBase + 0u] = vec4<f16>(
    f16(clamp(acc[0], -65000.0, 65000.0)),
    f16(clamp(acc[1], -65000.0, 65000.0)),
    f16(clamp(acc[2], -65000.0, 65000.0)),
    f16(clamp(acc[3], -65000.0, 65000.0)),
  );
  featDst[outBase + 1u] = vec4<f16>(
    f16(clamp(acc[4], -65000.0, 65000.0)),
    f16(clamp(acc[5], -65000.0, 65000.0)),
    f16(clamp(acc[6], -65000.0, 65000.0)),
    f16(clamp(acc[7], -65000.0, 65000.0)),
  );
  featDst[outBase + 2u] = vec4<f16>(
    f16(clamp(acc[8], -65000.0, 65000.0)),
    f16(clamp(acc[9], -65000.0, 65000.0)),
    f16(clamp(acc[10], -65000.0, 65000.0)),
    f16(clamp(acc[11], -65000.0, 65000.0)),
  );
  featDst[outBase + 3u] = vec4<f16>(
    f16(clamp(acc[12], -65000.0, 65000.0)),
    f16(clamp(acc[13], -65000.0, 65000.0)),
    f16(clamp(acc[14], -65000.0, 65000.0)),
    f16(clamp(acc[15], -65000.0, 65000.0)),
  );
}
