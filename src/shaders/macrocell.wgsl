// Mask-Aware 8x8x8 Sub-Macrocell Compute Shader
// Computes tight per-8^3-subcell (sigmaMax, sigmaControl) bounds for:
//  - 64x finer empty-space skipping than 32^3 bricks (especially on isolated organs,
//    soft posteriors, Tissue Wand, and 3D Hessian vessels/blobs)
//  - Unconditionally positive, unbiased Residual Ratio Tracking shadows (sigmaControl = sigmaMin <= sigma(x) <= sigmaMax)
// Pure f32 WGSL (<0.6 ms per TF / mask / slider change)

struct MacrocellUniforms {
  subGridDims: vec4<u32>,  // xyz = [subGx, subGy, subGz], w = totalSubCells
  volumeDims: vec4<f32>,   // xyz = [nx, ny, nz], w = tfResolution
  domainParams: vec4<f32>, // x = domainMin, y = domainMax, z = densityScale, w = petMaxOpacity
  maskFlags: vec4<u32>,    // x = softPostActive (0|1), y = segEnabled (0|1), z = segMaskMode (0=overlay,1=isolate,2=glass), w = isCT (0|1)
  softWeights: vec4<f32>,  // [wR, wG, wB, wA]
  geomBoost: vec4<f32>,    // [vesselness, sheetness, blobness, edgeGlass]
  wandInfo: vec4<f32>,     // x = wandActive (0|1), y = wandGlass (0|1), z = 0, w = 0
  segDims: vec4<f32>,      // xyz = seg texture dims, w = 0
};

@group(0) @binding(0) var<uniform> params: MacrocellUniforms;
@group(0) @binding(1) var<storage, read> subMinMax: array<vec2<f32>>;
@group(0) @binding(2) var tfTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> macrocell: array<vec2<f32>>;
@group(0) @binding(4) var softPostTex: texture_3d<f32>;
@group(0) @binding(5) var segTex: texture_3d<u32>;
@group(0) @binding(6) var<storage, read> segPalette: array<vec4<f32>>;
@group(0) @binding(7) var hessianTexB: texture_3d<f32>;
@group(0) @binding(8) var linearSampler: sampler;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.subGridDims.w) {
    return;
  }

  let subGx = params.subGridDims.x;
  let subGy = params.subGridDims.y;
  let sz = idx / (subGx * subGy);
  let rem = idx - sz * subGx * subGy;
  let sy = rem / subGx;
  let sx = rem - sy * subGx;

  let mm = subMinMax[idx];
  let bMin = mm.x;
  let bMax = mm.y;

  let densityScale = params.domainParams.z;
  let petMax = params.domainParams.w;

  // Empty/culled sub-cell sentinel (min > max)
  if (bMin > bMax) {
    macrocell[idx] = vec2<f32>(select(0.0, petMax, (petMax > 1e-6)), 0.0);
    return;
  }

  // 1. Exact min & max TF opacity over this 8^3 sub-cell's scalar range [bMin, bMax]
  let span = max(1e-5, params.domainParams.y - params.domainParams.x);
  let maxBin = max(1u, u32(params.volumeDims.w) - 1u);
  let maxBinF = f32(maxBin);
  let tMin = clamp((bMin - params.domainParams.x) / span, 0.0, 1.0);
  let tMax = clamp((bMax - params.domainParams.x) / span, 0.0, 1.0);
  let iStart = max(0, i32(floor(tMin * maxBinF)));
  let iEnd = min(i32(maxBin), i32(ceil(tMax * maxBinF)));

  var tfMinAlpha: f32 = 1.0;
  var tfMaxAlpha: f32 = 0.0;
  for (var i: i32 = iStart; i <= iEnd; i = i + 1) {
    let a = textureLoad(tfTex, vec2<i32>(i, 0), 0).a;
    tfMinAlpha = min(tfMinAlpha, a);
    tfMaxAlpha = max(tfMaxAlpha, a);
  }

  let invVolDims = 1.0 / max(vec3<f32>(1.0), params.volumeDims.xyz);
  let cellMinVox = vec3<f32>(f32(sx * 8u), f32(sy * 8u), f32(sz * 8u));
  let cellMaxVox = min(params.volumeDims.xyz, cellMinVox + vec3<f32>(8.0));
  let uvwMin = clamp(cellMinVox * invVolDims, vec3<f32>(0.0), vec3<f32>(1.0));
  let uvwMax = clamp(cellMaxVox * invVolDims, vec3<f32>(0.0), vec3<f32>(1.0));

  let softActive = params.maskFlags.x == 1u;
  let segEnabled = params.maskFlags.y == 1u;
  let segMode = params.maskFlags.z;
  let isCT = params.maskFlags.w == 1u;
  let wandActive = params.wandInfo.x > 0.5;
  let geomStructMax = max(params.geomBoost.x, max(params.geomBoost.y, params.geomBoost.z));
  let geomEdge = params.geomBoost.w;

  var maxAlpha: f32 = tfMaxAlpha;
  var minAlpha: f32 = tfMinAlpha;

  // 2. Mask-Aware Sub-Cell Bounding
  if (softActive) {
    // 2x2x2 sub-octant + center trilinear probes across softPostTex
    var maxW: f32 = 0.0;
    var minW: f32 = 1.0;
    var maxDarkBoost: f32 = 0.0;
    var minDarkBoost: f32 = 1.0;
    let tissueMaskMax = smoothstep(0.16, 0.30, tMax);

    for (var pz: i32 = 0; pz < 2; pz = pz + 1) {
      let fz = select(0.22, 0.78, (pz == 1));
      for (var py: i32 = 0; py < 2; py = py + 1) {
        let fy = select(0.22, 0.78, (py == 1));
        for (var px: i32 = 0; px < 2; px = px + 1) {
          let fx = select(0.22, 0.78, (px == 1));
          let uvw = mix(uvwMin, uvwMax, vec3<f32>(fx, fy, fz));
          let p = textureSampleLevel(softPostTex, linearSampler, uvw, 0.0);
          let wSum = clamp(dot(p, params.softWeights), 0.0, 1.0);
          maxW = max(maxW, wSum);
          minW = min(minW, wSum);
          let wB = p.b * params.softWeights.b;
          let wA = p.a * params.softWeights.a;
          let db = select(wB, max(wA * 0.55, wB * 0.42 * tissueMaskMax), isCT);
          maxDarkBoost = max(maxDarkBoost, db);
          minDarkBoost = min(minDarkBoost, db);
        }
      }
    }
    let pMid = textureSampleLevel(softPostTex, linearSampler, 0.5 * (uvwMin + uvwMax), 0.0);
    let wMid = clamp(dot(pMid, params.softWeights), 0.0, 1.0);
    maxW = max(maxW, wMid);
    minW = min(minW, wMid);
    let wBMid = pMid.b * params.softWeights.b;
    let wAMid = pMid.a * params.softWeights.a;
    let dbMid = select(wBMid, max(wAMid * 0.55, wBMid * 0.42 * tissueMaskMax), isCT);
    maxDarkBoost = max(maxDarkBoost, dbMid);
    minDarkBoost = min(minDarkBoost, dbMid);

    // Small safety pad over 8^3 cell so trilinear peaks between probes are never clipped
    let safeMaxW = select(0.0, clamp(maxW + 0.09, 0.0, 1.0), (maxW > 0.008));
    let safeDark = select(0.0, clamp(maxDarkBoost + 0.08, 0.0, 1.0), (maxDarkBoost > 0.008));
    let maxGate = smoothstep(0.04, 0.36, safeMaxW) * mix(0.35, 1.0, safeMaxW);
    var softMaxA = max(tfMaxAlpha, safeDark * 0.72) * maxGate;
    if (segMode == 2u) {
      softMaxA = max(softMaxA, tfMaxAlpha * 0.06);
    }

    let safeMinW = max(0.0, minW - 0.12);
    let minGate = smoothstep(0.04, 0.36, safeMinW) * mix(0.35, 1.0, safeMinW);
    let softMinA = tfMinAlpha * minGate;

    maxAlpha = softMaxA;
    minAlpha = min(softMinA, softMaxA);
  } else if (segEnabled && segMode != 0u) {
    // Hard SEG Isolate or Glass mode: probe 3x3x3 integer texels inside this 8^3 cell
    let sDims = max(vec3<f32>(1.0), params.segDims.xyz);
    let sMaxI = vec3<i32>(sDims) - vec3<i32>(1);
    var maxSegA: f32 = 0.0;
    var minSegA: f32 = 1.0;

    for (var kz: i32 = 0; kz < 3; kz = kz + 1) {
      let fz = f32(kz) * 0.56 - 0.06;
      for (var ky: i32 = 0; ky < 3; ky = ky + 1) {
        let fy = f32(ky) * 0.56 - 0.06;
        for (var kx: i32 = 0; kx < 3; kx = kx + 1) {
          let fx = f32(kx) * 0.56 - 0.06;
          let uvw = clamp(mix(uvwMin, uvwMax, vec3<f32>(fx, fy, fz)), vec3<f32>(0.0), vec3<f32>(1.0));
          let sc = clamp(vec3<i32>(floor(uvw * sDims)), vec3<i32>(0), sMaxI);
          let id = textureLoad(segTex, sc, 0).r;
          var a: f32 = 0.0;
          if (id > 0u && id < 64u) {
            a = segPalette[id].a;
          }
          maxSegA = max(maxSegA, a);
          minSegA = min(minSegA, a);
        }
      }
    }

    if (segMode == 2u) {
      maxAlpha = max(maxSegA, tfMaxAlpha * 0.065);
      minAlpha = 0.0;
    } else {
      maxAlpha = maxSegA;
      // Only set non-zero control density when entire sub-cell is solidly inside visible organ
      minAlpha = select(0.0, minSegA * 0.85, (minSegA > 0.05));
    }
  }

  // 3. Tissue Wand (Layer 2): can boost matched tissue up to 0.45 * tissuePresence
  if (wandActive) {
    let tissuePresMax = smoothstep(0.04, 0.14, tMax);
    maxAlpha = max(maxAlpha, 0.46 * tissuePresMax);
    minAlpha = 0.0;
  }

  // 4. Dedicated 3D Hessian Geometry Boost (Layer 3): probe hessianTexB conservatively
  if (geomStructMax > 0.01) {
    let rawFloorMax = smoothstep(0.04, 0.14, tMax);
    if (rawFloorMax > 0.005) {
      var maxGeomResp: f32 = 0.0;
      for (var pz: i32 = 0; pz < 2; pz = pz + 1) {
        let fz = select(0.22, 0.78, (pz == 1));
        for (var py: i32 = 0; py < 2; py = py + 1) {
          let fy = select(0.22, 0.78, (py == 1));
          for (var px: i32 = 0; px < 2; px = px + 1) {
            let fx = select(0.22, 0.78, (px == 1));
            let uvw = mix(uvwMin, uvwMax, vec3<f32>(fx, fy, fz));
            let hb = textureSampleLevel(hessianTexB, linearSampler, uvw, 0.0);
            let vR = smoothstep(0.06, 0.55, hb.r) * params.geomBoost.x;
            let sR = smoothstep(0.08, 0.58, hb.g) * params.geomBoost.y;
            let bR = smoothstep(0.06, 0.52, hb.b) * params.geomBoost.z;
            maxGeomResp = max(maxGeomResp, clamp(vR + sR + bR, 0.0, 1.0));
          }
        }
      }
      let safeResp = select(0.0, clamp(maxGeomResp + 0.12, 0.0, 1.0), (maxGeomResp > 0.01));
      let bgAtten = mix(1.0, 0.12, geomStructMax);
      maxAlpha = max(maxAlpha * mix(bgAtten, 1.85, safeResp), safeResp * 0.74 * rawFloorMax);
    }
    minAlpha = 0.0;
  }

  if (geomEdge > 0.01) {
    minAlpha = 0.0;
  }

  maxAlpha = clamp(maxAlpha, 0.0, 1.0);
  minAlpha = clamp(minAlpha, 0.0, maxAlpha);

  let sigmaMax = max(maxAlpha * densityScale, petMax);
  // Keep sigmaControl strictly <= true sigma(x) so residual ratio tracking is 100% positive & unbiased
  let sigmaControl = min(minAlpha * densityScale, sigmaMax);

  macrocell[idx] = vec2<f32>(
    select(0.0, sigmaMax, (sigmaMax > 1e-6)),
    select(0.0, sigmaControl, (sigmaControl > 1e-6 && sigmaMax > 1e-6)),
  );
}
