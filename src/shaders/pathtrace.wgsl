// Kinesis DICOM — Single-Pass WebGPU Volumetric Path Tracer, DVR, and MIP Shader
// Features:
//  - 32^3 -> 34^3 ghost-bordered brick atlas with seamless hardware trilinear filtering
//  - 3D DDA macrocell empty-space skipping + Woodcock delta tracking
//  - Gradient-weighted Hybrid GGX Microfacet BRDF + Henyey-Greenstein multi-scattering (3 bounces + RR)
//  - Residual ratio tracking shadow transmittance through macrocells
//  - Single-pass co-registered PET SUV emission (L_e) + SEG anatomical mask tinting
//  - Opacity-weighted pseudo-G-buffer (normal + linear depth) for SVGF edge-stopping denoising
//  - Pure f32 WGSL for 100% WebGPU portability (Metal / D3D12 / Vulkan)

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;

// Compile-time WGSL pipeline specialization constants (eliminates dead branches & VGPR bloat)
override SPEC_RENDER_MODE: u32 = 0u;  // 0 = PathTrace, 1 = DVR, 2 = MIP
override SPEC_HAS_PET: bool = false;
override SPEC_HAS_SEG: bool = false;
override SPEC_HAS_CUTAWAY: bool = false;
override SPEC_HAS_SPECTRA: bool = false; // SoftPosteriors || TissueWand || GeomBoost

struct PathTraceUniforms {
  worldToUvw: mat4x4<f32>,
  uvwToWorld: mat4x4<f32>,
  ctUvwToPetUvw: mat4x4<f32>,
  ctUvwToSegUvw: mat4x4<f32>,

  camPos: vec4<f32>,        // xyz = eye world mm, w = tanHalfFovY
  camRight: vec4<f32>,      // xyz = right unit, w = aspect
  camUp: vec4<f32>,         // xyz = up unit, w = volumeRadiusMm
  camForward: vec4<f32>,    // xyz = forward unit, w = huShift

  volumeDims: vec4<f32>,    // xyz = [nx, ny, nz], w = minSpacingMm
  spacingMm: vec4<f32>,     // xyz = [sx, sy, sz], w = 0
  atlasTexDims: vec4<f32>,  // xyz = [ax*34, ay*34, az*34], w = 0
  gridDims: vec4<u32>,      // xyz = [gx, gy, gz], w = totalBricks
  volAxisX: vec4<f32>,      // xyz = direction[0], w = domainMin
  volAxisY: vec4<f32>,      // xyz = direction[1], w = domainMax
  volAxisZ: vec4<f32>,      // xyz = direction[2], w = densityScale

  clipMin: vec4<f32>,       // xyz = clipMin uvw, w = brdfWeight
  clipMax: vec4<f32>,       // xyz = clipMax uvw, w = anisotropyG
  lightDir: vec4<f32>,      // xyz = key light dir (world unit), w = keyLightIntensity
  envParams: vec4<f32>,     // x = ambientIntensity, y = exposure, z = mprWindowCenter, w = mprWindowWidth

  petParams: vec4<f32>,     // x = petOpacity, y = petSuvMin, z = petSuvMax, w = segOpacity
  segDims: vec4<f32>,       // xyz = seg texture dims, w = segMaskMode (0=overlay, 1=isolate, 2=glass)

  screenInfo: vec4<u32>,    // x = activeWidth, y = activeHeight, z = sampleCount (1-based), w = frameIndex
  modeFlags: vec4<u32>,     // x = renderMode (0=PT, 1=DVR, 2=MIP), y = petEnabled, z = segEnabled, w = tfResolution

  cutawayOrigin: vec4<f32>, // xyz = mprCrosshairUvw, w = slabHalfWidthUvw
  cutawayFlags: vec4<u32>,  // x = cutawayMode (0=none,1=half,2=quad,3=slab), y = cutPlaneShading, z = octantMask, w = halfAxis

  softWeights: vec4<f32>,   // Layer 1: [wR, wG, wB, wA] soft tissue posterior weights in [0..1]
  geomBoost: vec4<f32>,     // Layer 3: [vesselness, sheetness, blobness, edgeGlass]
  wandFlags: vec4<f32>,     // Layer 2: x = wandEnabled (0|1), y = hasNeg (0|1), z = specificity, w = wandGlassContext (0|1)
  wandPosA: vec4<f32>,      // Layer 2: positive prototype features A
  wandPosB: vec4<f32>,      // Layer 2: positive prototype features B
  wandNegA: vec4<f32>,      // Layer 2: negative exclude prototype features A
  wandNegB: vec4<f32>,      // Layer 2: negative exclude prototype features B
  spectraFlags: vec4<u32>,  // x = softPosteriorsActive (0|1), y = isCT (0|1), z = maxBounces (0..3), w = fastInteractive (0|1)

  prevViewProj: mat4x4<f32>, // Previous frame camera projection for volumetric temporal reprojection
  temporalParams: vec4<f32>, // x = allowReproj (0|1), y = prevActiveW, z = prevActiveH, w = 0
  subGridDims: vec4<u32>,    // xyz = [subGx, subGy, subGz] (8^3 sub-macrocells), w = totalSubCells
};

// Group 0: Brick Atlas & Multimodal LUT Resources
@group(0) @binding(0) var atlasTex: texture_3d<f32>;
@group(0) @binding(1) var pageTableTex: texture_3d<u32>;
@group(0) @binding(2) var<storage, read> macrocell: array<vec2<f32>>;
@group(0) @binding(3) var tfTex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> tfRoughness: array<f32>;
@group(0) @binding(5) var petTex: texture_3d<f32>;
@group(0) @binding(6) var petLutTex: texture_2d<f32>;
@group(0) @binding(7) var segTex: texture_3d<u32>;
@group(0) @binding(8) var<storage, read> segPalette: array<vec4<f32>>;
@group(0) @binding(9) var linearSampler: sampler;
@group(0) @binding(10) var softPostTex: texture_3d<f32>;
@group(0) @binding(11) var featTexA: texture_3d<f32>;
@group(0) @binding(12) var featTexB: texture_3d<f32>;
@group(0) @binding(13) var hessianTexA: texture_3d<f32>;
@group(0) @binding(14) var hessianTexB: texture_3d<f32>;
@group(0) @binding(15) var shadowCacheTex: texture_3d<f32>;
@group(0) @binding(16) var<storage, read> tfPrefixSum: array<vec4<f32>>;
@group(0) @binding(17) var segSmoothTex: texture_3d<f32>;

// Group 1: Per-Frame Uniforms, Progressive/Temporal Targets & Blue Noise
@group(1) @binding(0) var<uniform> u: PathTraceUniforms;
@group(1) @binding(1) var accumIn: texture_2d<f32>;
@group(1) @binding(2) var accumOut: texture_storage_2d<rgba32float, write>;
@group(1) @binding(3) var gbufOut: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var prevGbufIn: texture_2d<f32>;
@group(1) @binding(5) var albedoOut: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var blueNoiseTex: texture_2d<f32>;

// ---------------------------------------------------------------------------
// PCG32 PRNG
// ---------------------------------------------------------------------------
fn pcgHash(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn randFloat(rng: ptr<function, u32>) -> f32 {
  *rng = pcgHash(*rng);
  return f32(*rng) * (1.0 / 4294967296.0);
}

fn safeNormalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let len2 = dot(v, v);
  if (len2 > 1e-12) {
    return v * inverseSqrt(len2);
  }
  return fallback;
}

// ---------------------------------------------------------------------------
// Brick Atlas Sampling (32^3 -> 34^3 with +1 ghost border)
// ---------------------------------------------------------------------------
fn sampleBrickedVolume(uvw: vec3<f32>) -> f32 {
  let dims = u.volumeDims.xyz;
  let vox = clamp(uvw * dims, vec3<f32>(0.0), dims - vec3<f32>(1e-4));
  let b = clamp(
    vec3<i32>(floor(vox * (1.0 / 32.0))),
    vec3<i32>(0),
    vec3<i32>(u.gridDims.xyz) - vec3<i32>(1),
  );
  let page = textureLoad(pageTableTex, b, 0);
  if (page.a == 0u) {
    // Empty/culled brick: return -1024 HU for CT or 0.0 for non-CT
    return u.camForward.w;
  }
  let localVox = clamp(vox - vec3<f32>(b) * 32.0, vec3<f32>(0.0), vec3<f32>(32.0));
  let atlasVox = vec3<f32>(page.rgb) * 34.0 + localVox + vec3<f32>(1.0);
  let atlasUvw = atlasVox / u.atlasTexDims.xyz;
  return textureSampleLevel(atlasTex, linearSampler, atlasUvw, 0.0).r - u.camForward.w;
}

fn getMacrocell(cell: vec3<i32>) -> vec2<f32> {
  let gx = u.subGridDims.x;
  let gy = u.subGridDims.y;
  let idx = u32(cell.x) + u32(cell.y) * gx + u32(cell.z) * gx * gy;
  return macrocell[idx];
}

// Conservative 3D L-infinity Chebyshev empty-space leap across up to 16 empty 8^3 sub-macrocells.
fn computeChebyshevSkipT(
  cell: vec3<i32>,
  skipCells: i32,
  tCur: f32,
  tBound: f32,
  roUvw: vec3<f32>,
  rdUvw: vec3<f32>,
  gridScale: vec3<f32>,
  gDir: vec3<f32>,
) -> f32 {
  let k = skipCells;
  let pCur = (roUvw + rdUvw * tCur) * gridScale;
  var tLeap = tBound;
  if (abs(gDir.x) > 1e-9) {
    let bx = f32(select(cell.x - (k - 1), cell.x + k, (gDir.x >= 0.0)));
    tLeap = min(tLeap, tCur + (bx - pCur.x) / gDir.x);
  }
  if (abs(gDir.y) > 1e-9) {
    let by = f32(select(cell.y - (k - 1), cell.y + k, (gDir.y >= 0.0)));
    tLeap = min(tLeap, tCur + (by - pCur.y) / gDir.y);
  }
  if (abs(gDir.z) > 1e-9) {
    let bz = f32(select(cell.z - (k - 1), cell.z + k, (gDir.z >= 0.0)));
    tLeap = min(tLeap, tCur + (bz - pCur.z) / gDir.z);
  }
  return tLeap;
}

// Central-difference gradient in patient world mm space (fallback at 1-voxel brick boundary seams)
fn computeGradientWorld(uvw: vec3<f32>) -> vec3<f32> {
  let invDims = 1.0 / u.volumeDims.xyz;
  let dx = vec3<f32>(invDims.x, 0.0, 0.0);
  let dy = vec3<f32>(0.0, invDims.y, 0.0);
  let dz = vec3<f32>(0.0, 0.0, invDims.z);

  let gx = (sampleBrickedVolume(uvw + dx) - sampleBrickedVolume(uvw - dx)) / (2.0 * max(1e-4, u.spacingMm.x));
  let gy = (sampleBrickedVolume(uvw + dy) - sampleBrickedVolume(uvw - dy)) / (2.0 * max(1e-4, u.spacingMm.y));
  let gz = (sampleBrickedVolume(uvw + dz) - sampleBrickedVolume(uvw - dz)) / (2.0 * max(1e-4, u.spacingMm.z));

  return u.volAxisX.xyz * gx + u.volAxisY.xyz * gy + u.volAxisZ.xyz * gz;
}

// Hit-Only Sigg & Hadwiger 8-Fetch Tricubic B-Spline Smooth C1 Gradient (within 34^3 ghost-bordered brick)
// Eliminates C0 trilinear voxel-grid faceting on zoomed-in vessels, cortical sulci, and bone surfaces
// for only +2 texture fetches compared to 6-tap central differences.
fn computeTricubicGradientWorld(uvw: vec3<f32>) -> vec3<f32> {
  let dims = u.volumeDims.xyz;
  let vox = clamp(uvw * dims, vec3<f32>(0.0), dims - vec3<f32>(1e-4));
  let b = clamp(
    vec3<i32>(floor(vox * (1.0 / 32.0))),
    vec3<i32>(0),
    vec3<i32>(u.gridDims.xyz) - vec3<i32>(1),
  );
  let page = textureLoad(pageTableTex, b, 0);
  if (page.a == 0u) {
    return vec3<f32>(0.0);
  }

  let localVox = vox - vec3<f32>(b) * 32.0;
  // Require 1.5-voxel interior margin so all 4 cubic B-spline taps stay inside the 34^3 brick
  if (any(localVox < vec3<f32>(1.5)) || any(localVox > vec3<f32>(30.5))) {
    return computeGradientWorld(uvw);
  }

  // Texel-center coordinate inside 34^3 brick (voxel center i lies at atlas coord page*34 + 1 + i + 0.5)
  let tc = localVox - vec3<f32>(0.5);
  let tcFloor = floor(tc);
  let f = tc - tcFloor;
  let f2 = f * f;
  let f3 = f2 * f;

  // Cubic B-spline basis weights
  let w0 = (1.0 / 6.0) * (1.0 - 3.0 * f + 3.0 * f2 - f3);
  let w1 = (1.0 / 6.0) * (4.0 - 6.0 * f2 + 3.0 * f3);
  let w2 = (1.0 / 6.0) * (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3);
  let w3 = (1.0 / 6.0) * f3;

  let g0 = w0 + w1;
  let g1 = w2 + w3;
  // Shifted hardware trilinear lookup coordinates (in brick-local texel space)
  let h0 = (w1 / max(vec3<f32>(1e-5), g0)) - vec3<f32>(0.5) + tcFloor;
  let h1 = (w3 / max(vec3<f32>(1e-5), g1)) + vec3<f32>(1.5) + tcFloor;

  let brickBase = vec3<f32>(page.rgb) * 34.0 + vec3<f32>(1.0);
  let invAtlas = 1.0 / u.atlasTexDims.xyz;
  let p0 = (brickBase + h0) * invAtlas;
  let p1 = (brickBase + h1) * invAtlas;

  // 8 hardware trilinear fetches (all inside the same resident brick!)
  let s000 = textureSampleLevel(atlasTex, linearSampler, vec3<f32>(p0.x, p0.y, p0.z), 0.0).r;
  let s100 = textureSampleLevel(atlasTex, linearSampler, vec3<f32>(p1.x, p0.y, p0.z), 0.0).r;
  let s010 = textureSampleLevel(atlasTex, linearSampler, vec3<f32>(p0.x, p1.y, p0.z), 0.0).r;
  let s110 = textureSampleLevel(atlasTex, linearSampler, vec3<f32>(p1.x, p1.y, p0.z), 0.0).r;
  let s001 = textureSampleLevel(atlasTex, linearSampler, vec3<f32>(p0.x, p0.y, p1.z), 0.0).r;
  let s101 = textureSampleLevel(atlasTex, linearSampler, vec3<f32>(p1.x, p0.y, p1.z), 0.0).r;
  let s011 = textureSampleLevel(atlasTex, linearSampler, vec3<f32>(p0.x, p1.y, p1.z), 0.0).r;
  let s111 = textureSampleLevel(atlasTex, linearSampler, vec3<f32>(p1.x, p1.y, p1.z), 0.0).r;

  // Smooth cubic-filtered partial derivatives along X, Y, Z from the exact same 8 fetches
  let sep = max(vec3<f32>(1e-4), h1 - h0);

  let vx0 = mix(mix(s000, s010, g1.y), mix(s001, s011, g1.y), g1.z);
  let vx1 = mix(mix(s100, s110, g1.y), mix(s101, s111, g1.y), g1.z);
  let gx = (vx1 - vx0) / (sep.x * max(1e-4, u.spacingMm.x));

  let vy0 = mix(mix(s000, s100, g1.x), mix(s001, s101, g1.x), g1.z);
  let vy1 = mix(mix(s010, s110, g1.x), mix(s011, s111, g1.x), g1.z);
  let gy = (vy1 - vy0) / (sep.y * max(1e-4, u.spacingMm.y));

  let vz0 = mix(mix(s000, s100, g1.x), mix(s010, s110, g1.x), g1.y);
  let vz1 = mix(mix(s001, s101, g1.x), mix(s011, s111, g1.x), g1.y);
  let gz = (vz1 - vz0) / (sep.z * max(1e-4, u.spacingMm.z));

  return u.volAxisX.xyz * gx + u.volAxisY.xyz * gy + u.volAxisZ.xyz * gz;
}

// ---------------------------------------------------------------------------
// Transfer Function, PET Emission & SEG Modulation
// ---------------------------------------------------------------------------
struct TFSample {
  albedo: vec3<f32>,
  opacity: f32,
  roughness: f32,
};

fn sampleTF(scalar: f32) -> TFSample {
  let dMin = u.volAxisX.w;
  let dMax = u.volAxisY.w;
  let t = clamp((scalar - dMin) / max(1e-5, dMax - dMin), 0.0, 1.0);
  let rgba = textureSampleLevel(tfTex, linearSampler, vec2<f32>(t, 0.5), 0.0);

  let maxIdx = max(1u, u.modeFlags.w - 1u);
  let fIdx = t * f32(maxIdx);
  let i0 = min(maxIdx, u32(floor(fIdx)));
  let i1 = min(maxIdx, i0 + 1u);
  let frac = fIdx - f32(i0);
  let rough = mix(tfRoughness[i0], tfRoughness[i1], frac);

  return TFSample(rgba.rgb, rgba.a, clamp(rough, 0.08, 0.98));
}

fn samplePrefixSum(t: f32) -> vec4<f32> {
  let maxIdx = max(1u, u.modeFlags.w - 1u);
  let fIdx = clamp(t, 0.0, 1.0) * f32(maxIdx);
  let i0 = min(maxIdx, u32(floor(fIdx)));
  let i1 = min(maxIdx, i0 + 1u);
  let frac = fIdx - f32(i0);
  return mix(tfPrefixSum[i0], tfPrefixSum[i1], frac);
}

// Exact Engel/Lum/Ma 1D Prefix-Sum Pre-Integrated Transfer Function across scalar slab [sFront, sBack]
fn samplePreintegratedTF(sFront: f32, sBack: f32) -> TFSample {
  let dMin = u.volAxisX.w;
  let invSpan = 1.0 / max(1e-5, u.volAxisY.w - dMin);
  let t0 = clamp((sFront - dMin) * invSpan, 0.0, 1.0);
  let t1 = clamp((sBack - dMin) * invSpan, 0.0, 1.0);
  let dt = t1 - t0;
  if (abs(dt) < 1e-4) {
    return sampleTF(0.5 * (sFront + sBack));
  }
  let p0 = samplePrefixSum(t0);
  let p1 = samplePrefixSum(t1);
  let avgAlpha = clamp((p1.a - p0.a) / dt, 0.0, 1.0);
  let avgPremul = (p1.rgb - p0.rgb) / dt;
  let avgCol = select(
    sampleTF(0.5 * (sFront + sBack)).albedo,
    clamp(avgPremul / max(1e-5, avgAlpha), vec3<f32>(0.0), vec3<f32>(1.0)),
    (avgAlpha > 1e-4),
  );
  let maxIdx = max(1u, u.modeFlags.w - 1u);
  let midIdx = min(maxIdx, u32(floor(0.5 * (t0 + t1) * f32(maxIdx))));
  let rough = clamp(tfRoughness[midIdx], 0.08, 0.98);
  return TFSample(avgCol, avgAlpha, rough);
}

fn samplePetEmission(ctUvw: vec3<f32>) -> vec4<f32> {
  if (!SPEC_HAS_PET || u.modeFlags.y == 0u || u.petParams.x <= 1e-4) {
    return vec4<f32>(0.0);
  }
  let petUvw = (u.ctUvwToPetUvw * vec4<f32>(ctUvw, 1.0)).xyz;
  if (any(petUvw < vec3<f32>(0.0)) || any(petUvw > vec3<f32>(1.0))) {
    return vec4<f32>(0.0);
  }
  let suv = textureSampleLevel(petTex, linearSampler, petUvw, 0.0).r;
  let suvNorm = clamp(
    (suv - u.petParams.y) / max(1e-4, u.petParams.z - u.petParams.y),
    0.0,
    1.0,
  );
  if (suvNorm <= 0.01) {
    return vec4<f32>(0.0);
  }
  let lut = textureSampleLevel(petLutTex, linearSampler, vec2<f32>(suvNorm, 0.5), 0.0);
  // Warm HDR emission boost for high-SUV hotspots
  let intensity = lut.a * u.petParams.x * (1.0 + 1.6 * suvNorm * suvNorm);
  return vec4<f32>(lut.rgb * intensity, suvNorm);
}

struct SegSample {
  id: u32,
  color: vec3<f32>,
  alpha: f32,
};

struct MediumSample {
  albedo: vec3<f32>,
  opacity: f32,
  roughness: f32,
  segId: u32,
  segAlpha: f32,
  segColor: vec3<f32>,
  isGlassShell: bool,
  isIsolatedOrgan: bool,
};

fn getSegMaskMode() -> u32 {
  if (!SPEC_HAS_SEG || u.modeFlags.z == 0u) {
    return 0u;
  }
  return u32(round(clamp(u.segDims.w, 0.0, 2.0)));
}

fn sampleSegSmooth(ctUvw: vec3<f32>) -> vec2<f32> {
  if (!SPEC_HAS_SEG || u.modeFlags.z == 0u) {
    return vec2<f32>(0.0);
  }
  let segUvw = (u.ctUvwToSegUvw * vec4<f32>(ctUvw, 1.0)).xyz;
  if (any(segUvw < vec3<f32>(0.0)) || any(segUvw > vec3<f32>(1.0))) {
    return vec2<f32>(0.0);
  }
  return textureSampleLevel(segSmoothTex, linearSampler, segUvw, 0.0).rg;
}

fn sampleSegRaw(ctUvw: vec3<f32>) -> SegSample {
  if (!SPEC_HAS_SEG || u.modeFlags.z == 0u) {
    return SegSample(0u, vec3<f32>(0.0), 0.0);
  }
  let segUvw = (u.ctUvwToSegUvw * vec4<f32>(ctUvw, 1.0)).xyz;
  if (any(segUvw < vec3<f32>(0.0)) || any(segUvw > vec3<f32>(1.0))) {
    return SegSample(0u, vec3<f32>(0.0), 0.0);
  }
  let dims = max(vec3<f32>(1.0), u.segDims.xyz);
  let vox = clamp(vec3<i32>(floor(segUvw * dims)), vec3<i32>(0), vec3<i32>(dims) - vec3<i32>(1));
  let segId = textureLoad(segTex, vox, 0).r;
  if (segId == 0u) {
    return SegSample(0u, vec3<f32>(0.0), 0.0);
  }
  let col = segPalette[min(segId, 63u)];
  return SegSample(segId, col.rgb, col.a);
}

// Resolves segment color & ID at curved sub-voxel organic boundaries without dark edge fringes
fn sampleSegNearestVisible(ctUvw: vec3<f32>) -> SegSample {
  let center = sampleSegRaw(ctUvw);
  if (center.id > 0u && center.alpha > 0.005) {
    return center;
  }
  let segUvw = (u.ctUvwToSegUvw * vec4<f32>(ctUvw, 1.0)).xyz;
  if (any(segUvw < vec3<f32>(0.0)) || any(segUvw > vec3<f32>(1.0))) {
    return SegSample(0u, vec3<f32>(0.0), 0.0);
  }
  let dims = max(vec3<f32>(1.0), u.segDims.xyz);
  let smoothDims = max(vec3<f32>(textureDimensions(segSmoothTex)), vec3<f32>(1.0));
  let dimsMax = vec3<i32>(dims) - vec3<i32>(1);
  let vox = clamp(vec3<i32>(floor(segUvw * dims)), vec3<i32>(0), dimsMax);
  let step = max(vec3<i32>(1), vec3<i32>(ceil(dims / smoothDims)));

  var best = SegSample(0u, vec3<f32>(0.0), 0.0);
  let offsets = array<vec3<i32>, 6>(
    vec3<i32>(step.x, 0, 0),
    vec3<i32>(-step.x, 0, 0),
    vec3<i32>(0, step.y, 0),
    vec3<i32>(0, -step.y, 0),
    vec3<i32>(0, 0, step.z),
    vec3<i32>(0, 0, -step.z),
  );
  for (var k: i32 = 0; k < 6; k = k + 1) {
    let nc = clamp(vox + offsets[k], vec3<i32>(0), dimsMax);
    let nid = textureLoad(segTex, nc, 0).r;
    if (nid > 0u) {
      let col = segPalette[min(nid, 63u)];
      if (col.a > best.alpha) {
        best = SegSample(nid, col.rgb, col.a);
      }
    }
  }
  if (best.id > 0u) {
    return best;
  }
  // Diagonal corner fallback on curved corners
  let diag = array<vec3<i32>, 4>(
    vec3<i32>(step.x, step.y, step.z),
    vec3<i32>(-step.x, -step.y, -step.z),
    vec3<i32>(step.x, -step.y, 0),
    vec3<i32>(-step.x, step.y, 0),
  );
  for (var k: i32 = 0; k < 4; k = k + 1) {
    let nc = clamp(vox + diag[k], vec3<i32>(0), dimsMax);
    let nid = textureLoad(segTex, nc, 0).r;
    if (nid > 0u) {
      let col = segPalette[min(nid, 63u)];
      if (col.a > best.alpha) {
        best = SegSample(nid, col.rgb, col.a);
      }
    }
  }
  return best;
}

fn sampleSegColor(ctUvw: vec3<f32>) -> vec4<f32> {
  if (!SPEC_HAS_SEG || u.modeFlags.z == 0u || u.petParams.w <= 1e-4) {
    return vec4<f32>(0.0);
  }
  let sm = sampleSegSmooth(ctUvw);
  let surfMask = smoothstep(0.36, 0.56, sm.x);
  if (surfMask <= 0.01 || sm.y <= 0.004) {
    return vec4<f32>(0.0);
  }
  let seg = sampleSegNearestVisible(ctUvw);
  if (seg.id == 0u || seg.alpha <= 1e-4) {
    return vec4<f32>(0.0);
  }
  let localOpacity = clamp(sm.y / max(0.08, sm.x), 0.0, 1.0);
  return vec4<f32>(seg.color, localOpacity * surfMask * u.petParams.w);
}

// Silky C1 hardware-trilinear surface normal from 3D Gaussian-smoothed segSmoothTex
// Eliminates cubic voxel facets and Z-slice pancake rings on tumors and organs
fn sampleSegSmoothNormal(ctUvw: vec3<f32>, _targetId: u32) -> vec3<f32> {
  let segUvw = (u.ctUvwToSegUvw * vec4<f32>(ctUvw, 1.0)).xyz;
  if (any(segUvw < vec3<f32>(0.0)) || any(segUvw > vec3<f32>(1.0))) {
    return vec3<f32>(0.0);
  }
  let smoothDims = max(vec3<f32>(textureDimensions(segSmoothTex)), vec3<f32>(1.0));
  let stepUvw = vec3<f32>(1.25) / smoothDims;
  let dx = vec3<f32>(stepUvw.x, 0.0, 0.0);
  let dy = vec3<f32>(0.0, stepUvw.y, 0.0);
  let dz = vec3<f32>(0.0, 0.0, stepUvw.z);

  let px = textureSampleLevel(segSmoothTex, linearSampler, clamp(segUvw + dx, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).rg;
  let nx = textureSampleLevel(segSmoothTex, linearSampler, clamp(segUvw - dx, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).rg;
  let py = textureSampleLevel(segSmoothTex, linearSampler, clamp(segUvw + dy, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).rg;
  let ny = textureSampleLevel(segSmoothTex, linearSampler, clamp(segUvw - dy, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).rg;
  let pz = textureSampleLevel(segSmoothTex, linearSampler, clamp(segUvw + dz, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).rg;
  let nz = textureSampleLevel(segSmoothTex, linearSampler, clamp(segUvw - dz, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).rg;

  let fPx = px.y + px.x * 0.35;
  let fNx = nx.y + nx.x * 0.35;
  let fPy = py.y + py.x * 0.35;
  let fNy = ny.y + ny.x * 0.35;
  let fPz = pz.y + pz.x * 0.35;
  let fNz = nz.y + nz.x * 0.35;

  let physSpan = max(vec3<f32>(1e-3), u.volumeDims.xyz * u.spacingMm.xyz);
  let stepMm = max(vec3<f32>(1e-4), 2.0 * stepUvw * physSpan);
  let gx = (fPx - fNx) / stepMm.x;
  let gy = (fPy - fNy) / stepMm.y;
  let gz = (fPz - fNz) / stepMm.z;

  let gradWorld = u.volAxisX.xyz * gx + u.volAxisY.xyz * gy + u.volAxisZ.xyz * gz;
  let len2 = dot(gradWorld, gradWorld);
  if (len2 <= 1e-10) {
    return vec3<f32>(0.0);
  }
  return -gradWorld * inverseSqrt(len2);
}

fn blendOrganNormal(hitUvw: vec3<f32>, rawNormal: vec3<f32>, gradMag: f32, segId: u32) -> vec3<f32> {
  if (!SPEC_HAS_SEG) {
    return rawNormal;
  }
  let segN = sampleSegSmoothNormal(hitUvw, segId);
  if (dot(segN, segN) <= 0.25) {
    return rawNormal;
  }
  let domainSpan = max(1.0, u.volAxisY.w - u.volAxisX.w);
  let rawStrength = clamp((gradMag / domainSpan) * 24.0, 0.0, 1.0);
  var alignedRaw = rawNormal;
  if (dot(alignedRaw, segN) < 0.0) {
    alignedRaw = -alignedRaw;
  }
  return safeNormalize(mix(segN, alignedRaw, 0.28 * rawStrength), segN);
}

// Smooth hardware-trilinear normal from softPostTex.b (dark-CSF ventricles in T1 MRI)
// Only blends where raw CT/MRI gradient is weak so cortical sulci retain 100% real anatomy gradients
fn blendSoftPostCsfNormal(hitUvw: vec3<f32>, rawNormal: vec3<f32>, gradMag: f32) -> vec3<f32> {
  if (!SPEC_HAS_SPECTRA) {
    return rawNormal;
  }
  let pCenter = textureSampleLevel(softPostTex, linearSampler, hitUvw, 0.0);
  let csfW = pCenter.b * u.softWeights.b;
  if (csfW <= 0.18) {
    return rawNormal;
  }
  let stepUvw = vec3<f32>(1.5) / max(vec3<f32>(1.0), u.volumeDims.xyz);
  let dx = vec3<f32>(stepUvw.x, 0.0, 0.0);
  let dy = vec3<f32>(0.0, stepUvw.y, 0.0);
  let dz = vec3<f32>(0.0, 0.0, stepUvw.z);

  let gx = (textureSampleLevel(softPostTex, linearSampler, clamp(hitUvw + dx, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).b -
            textureSampleLevel(softPostTex, linearSampler, clamp(hitUvw - dx, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).b) /
           max(1e-4, u.spacingMm.x);
  let gy = (textureSampleLevel(softPostTex, linearSampler, clamp(hitUvw + dy, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).b -
            textureSampleLevel(softPostTex, linearSampler, clamp(hitUvw - dy, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).b) /
           max(1e-4, u.spacingMm.y);
  let gz = (textureSampleLevel(softPostTex, linearSampler, clamp(hitUvw + dz, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).b -
            textureSampleLevel(softPostTex, linearSampler, clamp(hitUvw - dz, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).b) /
           max(1e-4, u.spacingMm.z);

  let gradWorld = u.volAxisX.xyz * gx + u.volAxisY.xyz * gy + u.volAxisZ.xyz * gz;
  let len2 = dot(gradWorld, gradWorld);
  if (len2 <= 1e-10) {
    return rawNormal;
  }
  let csfN = -gradWorld * inverseSqrt(len2);
  let domainSpan = max(1.0, u.volAxisY.w - u.volAxisX.w);
  let rawWeakness = 1.0 - clamp((gradMag / domainSpan) * 20.0, 0.0, 1.0);
  var alignedRaw = rawNormal;
  if (dot(alignedRaw, csfN) < 0.0) {
    alignedRaw = -alignedRaw;
  }
  let blendAmt = clamp(csfW * (0.35 + 0.55 * rawWeakness), 0.0, 0.85);
  return safeNormalize(mix(alignedRaw, csfN, blendAmt), csfN);
}

fn evalMediumSample(ctUvw: vec3<f32>, rawScalar: f32) -> MediumSample {
  let segMode = getSegMaskMode();
  let rawNorm = clamp(
    (rawScalar - u.volAxisX.w) / max(1e-5, u.volAxisY.w - u.volAxisX.w),
    0.0,
    1.0,
  );
  var med: MediumSample;

  // Layer 1: Continuous Hardware-Trilinear Soft Probabilistic Tissue Gating
  if (SPEC_HAS_SPECTRA && u.spectraFlags.x == 1u) {
    let tf = sampleTF(rawScalar);
    let p = textureSampleLevel(softPostTex, linearSampler, ctUvw, 0.0);
    let pSum = clamp(p.r + p.g + p.b + p.a, 0.0, 1.0);
    let wSum = clamp(dot(p, u.softWeights), 0.0, 1.0);
    let isCT = u.spectraFlags.y == 1u;

    // Modality-calibrated clinical tissue-spectrum palette over real CT/MRI anatomical shading
    let cR = select(vec3<f32>(0.90, 0.60, 0.56), vec3<f32>(0.94, 0.90, 0.82), isCT); // MR Cortex | CT Skeleton
    let cG = select(vec3<f32>(0.95, 0.90, 0.82), vec3<f32>(0.92, 0.28, 0.30), isCT); // MR White  | CT Vascular
    let cB = select(vec3<f32>(0.34, 0.80, 0.98), vec3<f32>(0.88, 0.62, 0.56), isCT); // MR CSF    | CT Brain & Organs
    let cA = select(vec3<f32>(0.96, 0.68, 0.28), vec3<f32>(0.32, 0.82, 0.92), isCT); // MR Deep   | CT Airways & Lungs

    let wR = p.r * u.softWeights.r;
    let wG = p.g * u.softWeights.g;
    let wB = p.b * u.softWeights.b;
    let wA = p.a * u.softWeights.a;
    let tintAccum = cR * wR + cG * wG + cB * wB + cA * wA;
    let spectrumTint = tintAccum / max(1e-4, wSum);

    // Sculpt dark cavities (MR CSF ventricles or CT airways) & give CT soft organs subtle sculpted opacity
    let tissueMask = smoothstep(0.16, 0.30, rawNorm);
    let darkBoost = select(wB, max(wA * 0.55, wB * 0.42 * tissueMask), isCT);
    let anatomicalOpacity = max(tf.opacity, darkBoost * 0.72);
    let gate = smoothstep(0.04, 0.36, wSum) * mix(0.35, 1.0, wSum);
    var gatedOpacity = anatomicalOpacity * gate;

    let boostRatio = clamp(darkBoost / max(1e-4, wSum), 0.0, 1.0);
    let tintMix = mix(0.34, 0.78, boostRatio);
    var gatedAlbedo = mix(tf.albedo, spectrumTint, tintMix);
    var gatedRough = mix(tf.roughness, 0.24, clamp(darkBoost, 0.0, 1.0));
    var glassFlag = false;

    if (segMode == 2u) {
      let suppressedW = clamp(pSum - wSum, 0.0, 1.0);
      let glassAlpha = tf.opacity * 0.055 * (1.0 - smoothstep(0.05, 0.34, wSum)) * mix(0.65, 1.0, suppressedW);
      if (glassAlpha > gatedOpacity) {
        gatedOpacity = glassAlpha;
        gatedAlbedo = mix(tf.albedo, vec3<f32>(0.70, 0.76, 0.86), 0.66);
        gatedRough = 0.24;
        glassFlag = true;
      }
    }

    med = MediumSample(gatedAlbedo, gatedOpacity, gatedRough, 0u, 0.0, vec3<f32>(0.0), glassFlag, false);
  } else if (!SPEC_HAS_SEG || segMode == 0u) {
    let tf = sampleTF(rawScalar);
    let segCol = sampleSegColor(ctUvw);
    med = MediumSample(tf.albedo, tf.opacity, tf.roughness, 0u, segCol.a, segCol.rgb, false, false);
  } else {
    let sm = sampleSegSmooth(ctUvw);
    let surfMask = smoothstep(0.38, 0.56, sm.x);
    if (surfMask > 0.01 && sm.y > 0.004) {
      let seg = sampleSegNearestVisible(ctUvw);
      if (seg.id > 0u) {
        let localOpacity = clamp(sm.y / max(0.08, sm.x), 0.0, 1.0);
        let organAlpha = clamp(localOpacity * surfMask, 0.0, 1.0);
        let organAlbedo = clamp(
          seg.color * (0.72 + 0.36 * rawNorm),
          vec3<f32>(0.02),
          vec3<f32>(1.0),
        );
        let organRough = mix(0.20, 0.32, organAlpha);
        med = MediumSample(organAlbedo, organAlpha, organRough, seg.id, organAlpha, seg.color, false, true);
      } else if (segMode == 2u) {
        let tf = sampleTF(rawScalar);
        let glassAlpha = tf.opacity * 0.06;
        let glassAlbedo = mix(tf.albedo, vec3<f32>(0.72, 0.76, 0.84), 0.65);
        med = MediumSample(glassAlbedo, glassAlpha, 0.24, 0u, 0.0, vec3<f32>(0.0), true, false);
      } else {
        med = MediumSample(vec3<f32>(0.0), 0.0, 0.5, 0u, 0.0, vec3<f32>(0.0), false, false);
      }
    } else if (segMode == 2u) {
      let tf = sampleTF(rawScalar);
      let glassAlpha = tf.opacity * 0.06;
      let glassAlbedo = mix(tf.albedo, vec3<f32>(0.72, 0.76, 0.84), 0.65);
      med = MediumSample(glassAlbedo, glassAlpha, 0.24, 0u, 0.0, vec3<f32>(0.0), true, false);
    } else {
      // segMode == 1u (isolate): erase non-segmented & hidden anatomy completely
      med = MediumSample(vec3<f32>(0.0), 0.0, 0.5, 0u, 0.0, vec3<f32>(0.0), false, false);
    }
  }

  // Layer 2: Zero-Shot 8-D Learned + Geometric Tissue Wand (RBF prototype + negative repulsion)
  let wandOn = SPEC_HAS_SPECTRA && (u.wandFlags.x > 0.5);
  if (wandOn) {
    let fa = textureSampleLevel(featTexA, linearSampler, ctUvw, 0.0);
    let fb = textureSampleLevel(featTexB, linearSampler, ctUvw, 0.0);
    let dA = fa - u.wandPosA;
    let dB = fb - u.wandPosB;
    let dPos2 = dot(dA, dA) + dot(dB, dB);
    let sigma2 = mix(0.42, 0.025, clamp(u.wandFlags.z, 0.0, 1.0));
    var matchScore = exp(-dPos2 / max(0.004, sigma2));

    if (u.wandFlags.y > 0.5) {
      let nA = fa - u.wandNegA;
      let nB = fb - u.wandNegB;
      let dNeg2 = dot(nA, nA) + dot(nB, nB);
      let negScore = exp(-dNeg2 / max(0.004, sigma2 * 1.15));
      matchScore = clamp(matchScore - negScore * 0.95, 0.0, 1.0);
    }

    let wandMask = smoothstep(0.22, 0.72, matchScore);
    let tissuePresence = smoothstep(0.04, 0.14, rawNorm);
    let matchedOpacity = max(med.opacity, wandMask * 0.45 * tissuePresence);
    let matchedAlbedo = mix(med.albedo, vec3<f32>(0.95, 0.68, 0.84), 0.28 * wandMask);
    let matchedRough = mix(med.roughness, 0.26, 0.35 * wandMask);

    if (u.wandFlags.w > 0.5) {
      // Keep non-matching anatomy as a 4.5% cool frosted glass context shell
      let glassOpacity = med.opacity * 0.045;
      let glassAlbedo = mix(med.albedo, vec3<f32>(0.68, 0.76, 0.88), 0.68);
      med.opacity = mix(glassOpacity, matchedOpacity, wandMask);
      med.albedo = mix(glassAlbedo, matchedAlbedo, wandMask);
      med.roughness = mix(0.24, matchedRough, wandMask);
      if (wandMask < 0.18 && glassOpacity > 0.001) {
        med.isGlassShell = true;
      }
    } else {
      med.opacity = matchedOpacity * wandMask;
      med.albedo = matchedAlbedo;
      med.roughness = matchedRough;
    }
  }

  // Layer 3: Dedicated Immutable 3D Hessian Differential-Geometry Spectra
  // (Vesselness / Sheetness / Blobness / Edge Glass — decoupled from MeshNet neural embeddings)
  let gVessel = u.geomBoost.x;
  let gSheet = u.geomBoost.y;
  let gBlob = u.geomBoost.z;
  let gEdge = u.geomBoost.w;
  let geomOn = SPEC_HAS_SPECTRA && ((gVessel > 0.01) || (gSheet > 0.01) || (gBlob > 0.01) || (gEdge > 0.01));

  if (geomOn) {
    let ha = textureSampleLevel(hessianTexA, linearSampler, ctUvw, 0.0);
    let hb = textureSampleLevel(hessianTexB, linearSampler, ctUvw, 0.0);
    let structMax = max(gVessel, max(gSheet, gBlob));
    if (structMax > 0.01) {
      let vResp = smoothstep(0.06, 0.55, hb.r) * gVessel;
      let sResp = smoothstep(0.08, 0.58, hb.g) * gSheet;
      let bResp = smoothstep(0.06, 0.52, hb.b) * gBlob;
      let respSum = vResp + sResp + bResp;
      let totalResp = clamp(respSum, 0.0, 1.0);

      let bgAtten = mix(1.0, 0.12, structMax);
      let intensityFloor = smoothstep(0.05, 0.15, ha.r) * smoothstep(0.04, 0.14, rawNorm);
      med.opacity = max(med.opacity * mix(bgAtten, 1.85, totalResp), totalResp * 0.72 * intensityFloor);

      if (respSum > 1e-4) {
        let vCol = vec3<f32>(0.94, 0.22, 0.26); // Glossy crimson-coral arterial vessels
        let sCol = vec3<f32>(0.90, 0.78, 0.84); // Warm ivory-mauve cortical ribbons / membranes
        let bCol = vec3<f32>(0.98, 0.72, 0.18); // Vivid amber-gold nodules / lesions
        let geomTint = (vCol * vResp + sCol * sResp + bCol * bResp) / respSum;
        med.albedo = mix(med.albedo, geomTint, clamp(totalResp * 0.82, 0.0, 0.88));

        let targetRough = (0.18 * vResp + 0.32 * sResp + 0.22 * bResp) / respSum;
        med.roughness = mix(med.roughness, targetRough, totalResp);
      }
    }

    if (gEdge > 0.01) {
      // Boundary-only glass mode: dissolve homogeneous interiors while preserving crisp edges
      med.opacity = med.opacity * mix(1.0, smoothstep(0.08, 0.55, ha.g), gEdge);
    }
  }

  med.opacity = clamp(med.opacity, 0.0, 1.0);
  med.roughness = clamp(med.roughness, 0.08, 0.98);
  return med;
}

// ---------------------------------------------------------------------------
// Ray-AABB Intersection (in UVW space, returns [tEnter, tExit] in mm)
// ---------------------------------------------------------------------------
fn intersectClipBox(roUvw: vec3<f32>, rdUvw: vec3<f32>, boxMin: vec3<f32>, boxMax: vec3<f32>) -> vec2<f32> {
  let invD = vec3<f32>(
    select(1e30, 1.0 / rdUvw.x, abs(rdUvw.x) > 1e-12),
    select(1e30, 1.0 / rdUvw.y, abs(rdUvw.y) > 1e-12),
    select(1e30, 1.0 / rdUvw.z, abs(rdUvw.z) > 1e-12),
  );
  let t0 = (boxMin - roUvw) * invD;
  let t1 = (boxMax - roUvw) * invD;
  let tSmaller = min(t0, t1);
  let tLarger = max(t0, t1);
  let tEnter = max(tSmaller.x, max(tSmaller.y, tSmaller.z));
  let tExit = min(tLarger.x, min(tLarger.y, tLarger.z));
  return vec2<f32>(tEnter, tExit);
}

// ---------------------------------------------------------------------------
// Surgical Cutaway Geometry & Embedded Clinical Cross-Section Shading
// ---------------------------------------------------------------------------
struct EffectiveClipBox {
  minB: vec3<f32>,
  maxB: vec3<f32>,
};

struct CutFaceInfo {
  enabled: bool,
  axis: u32, // 0 = Sagittal (X), 1 = Coronal (Y), 2 = Axial (Z)
  normal: vec3<f32>,
};

struct CutSurfaceEval {
  hit: bool,
  color: vec3<f32>,
  normal: vec3<f32>,
};

fn isCutAway(uvw: vec3<f32>) -> bool {
  if (!SPEC_HAS_CUTAWAY) {
    return false;
  }
  let mode = u.cutawayFlags.x;
  if (mode == 0u) {
    return false;
  }
  let cut = u.cutawayOrigin.xyz;
  if (mode == 3u) {
    return abs(uvw.z - cut.z) > u.cutawayOrigin.w;
  }
  let mask = u.cutawayFlags.z;
  let cutX = select((uvw.x < cut.x), (uvw.x > cut.x), (mask & 1u) != 0u);
  let cutY = select((uvw.y < cut.y), (uvw.y > cut.y), (mask & 2u) != 0u);
  let cutZ = select((uvw.z < cut.z), (uvw.z > cut.z), (mask & 4u) != 0u);
  if (mode == 1u) {
    let axis = u.cutawayFlags.w;
    if (axis == 0u) {
      return cutX;
    } else if (axis == 1u) {
      return cutY;
    }
    return cutZ;
  }
  // mode == 2u: Surgical Octant Cutaway (carves only the camera-facing octant)
  return cutX && cutY && cutZ;
}

fn getEffectiveClipBox(boxMin: vec3<f32>, boxMax: vec3<f32>) -> EffectiveClipBox {
  if (!SPEC_HAS_CUTAWAY) {
    return EffectiveClipBox(boxMin, boxMax);
  }
  var bMin = boxMin;
  var bMax = boxMax;
  let mode = u.cutawayFlags.x;
  let cut = clamp(u.cutawayOrigin.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  if (mode == 1u) {
    let mask = u.cutawayFlags.z;
    let axis = u.cutawayFlags.w;
    if (axis == 0u) {
      if ((mask & 1u) != 0u) { bMax.x = min(bMax.x, cut.x); } else { bMin.x = max(bMin.x, cut.x); }
    } else if (axis == 1u) {
      if ((mask & 2u) != 0u) { bMax.y = min(bMax.y, cut.y); } else { bMin.y = max(bMin.y, cut.y); }
    } else {
      if ((mask & 4u) != 0u) { bMax.z = min(bMax.z, cut.z); } else { bMin.z = max(bMin.z, cut.z); }
    }
  } else if (mode == 3u) {
    let halfW = max(0.01, u.cutawayOrigin.w);
    bMin.z = max(bMin.z, cut.z - halfW);
    bMax.z = min(bMax.z, cut.z + halfW);
  }
  return EffectiveClipBox(bMin, bMax);
}

fn getOctantCutBox() -> EffectiveClipBox {
  let cut = clamp(u.cutawayOrigin.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let mask = u.cutawayFlags.z;
  let cMin = vec3<f32>(
    select(0.0, cut.x, (mask & 1u) != 0u),
    select(0.0, cut.y, (mask & 2u) != 0u),
    select(0.0, cut.z, (mask & 4u) != 0u),
  );
  let cMax = vec3<f32>(
    select(cut.x, 1.0, (mask & 1u) != 0u),
    select(cut.y, 1.0, (mask & 2u) != 0u),
    select(cut.z, 1.0, (mask & 4u) != 0u),
  );
  return EffectiveClipBox(cMin, cMax);
}

fn detectBoxEntryCutFace(uvw: vec3<f32>, effMin: vec3<f32>, effMax: vec3<f32>, rayEntered: bool) -> CutFaceInfo {
  if (!rayEntered) {
    return CutFaceInfo(false, 0u, vec3<f32>(0.0));
  }
  let dMinX = abs(uvw.x - effMin.x);
  let dMaxX = abs(uvw.x - effMax.x);
  let dMinY = abs(uvw.y - effMin.y);
  let dMaxY = abs(uvw.y - effMax.y);
  let dMinZ = abs(uvw.z - effMin.z);
  let dMaxZ = abs(uvw.z - effMax.z);

  var bestD = dMinX;
  var faceIdx: u32 = 0u;
  if (dMaxX < bestD) { bestD = dMaxX; faceIdx = 1u; }
  if (dMinY < bestD) { bestD = dMinY; faceIdx = 2u; }
  if (dMaxY < bestD) { bestD = dMaxY; faceIdx = 3u; }
  if (dMinZ < bestD) { bestD = dMinZ; faceIdx = 4u; }
  if (dMaxZ < bestD) { bestD = dMaxZ; faceIdx = 5u; }

  if (faceIdx == 0u) {
    return CutFaceInfo(effMin.x > 0.001, 0u, -u.volAxisX.xyz);
  } else if (faceIdx == 1u) {
    return CutFaceInfo(effMax.x < 0.999, 0u, u.volAxisX.xyz);
  } else if (faceIdx == 2u) {
    return CutFaceInfo(effMin.y > 0.001, 1u, -u.volAxisY.xyz);
  } else if (faceIdx == 3u) {
    return CutFaceInfo(effMax.y < 0.999, 1u, u.volAxisY.xyz);
  } else if (faceIdx == 4u) {
    return CutFaceInfo(effMin.z > 0.001, 2u, -u.volAxisZ.xyz);
  }
  return CutFaceInfo(effMax.z < 0.999, 2u, u.volAxisZ.xyz);
}

fn detectOctantExitCutFace(uvw: vec3<f32>) -> CutFaceInfo {
  let cut = clamp(u.cutawayOrigin.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let mask = u.cutawayFlags.z;
  let dx = abs(uvw.x - cut.x);
  let dy = abs(uvw.y - cut.y);
  let dz = abs(uvw.z - cut.z);

  if (dx <= dy && dx <= dz) {
    let n = select(-u.volAxisX.xyz, u.volAxisX.xyz, (mask & 1u) != 0u);
    return CutFaceInfo(true, 0u, n);
  } else if (dy <= dz) {
    let n = select(-u.volAxisY.xyz, u.volAxisY.xyz, (mask & 2u) != 0u);
    return CutFaceInfo(true, 1u, n);
  }
  let n = select(-u.volAxisZ.xyz, u.volAxisZ.xyz, (mask & 4u) != 0u);
  return CutFaceInfo(true, 2u, n);
}

fn isTissueScalar(rawScalar: f32) -> bool {
  if (u.camForward.w < -500.0) {
    // CT Hounsfield Units: exterior room air (-1000 HU) stays transparent; sliced anatomy & lung render cleanly
    return rawScalar > -920.0;
  }
  let dMin = u.volAxisX.w;
  let dMax = u.volAxisY.w;
  let norm = (rawScalar - dMin) / max(1e-5, dMax - dMin);
  return norm > 0.095;
}

fn getPlaneAccentColor(axis: u32) -> vec3<f32> {
  if (axis == 0u) {
    return vec3<f32>(0.96, 0.70, 0.22); // Sagittal amber
  } else if (axis == 1u) {
    return vec3<f32>(0.22, 0.78, 0.92); // Coronal cyan
  }
  return vec3<f32>(0.76, 0.42, 0.82);   // Axial mauve
}

fn evalCutPlaneSurface(
  cutUvw: vec3<f32>,
  face: CutFaceInfo,
  rayDir: vec3<f32>,
  keyDir: vec3<f32>,
) -> CutSurfaceEval {
  if (!SPEC_HAS_CUTAWAY || !face.enabled) {
    return CutSurfaceEval(false, vec3<f32>(0.0), vec3<f32>(0.0));
  }
  let clampedUvw = clamp(cutUvw, vec3<f32>(0.0), vec3<f32>(1.0));
  let rawScalar = sampleBrickedVolume(clampedUvw);
  let segMode = getSegMaskMode();
  let segSm = sampleSegSmooth(clampedUvw);
  let segCol = sampleSegColor(clampedUvw);
  let petEm = samplePetEmission(clampedUvw);
  let hasSegOrgan = segSm.x > 0.44 && segSm.y > 0.005;

  if (segMode == 1u) {
    // Isolate mode: cut faces show only visible segmented organs (+ optional PET)
    if (!hasSegOrgan && petEm.a <= 0.08) {
      return CutSurfaceEval(false, vec3<f32>(0.0), vec3<f32>(0.0));
    }
  } else {
    // Exterior air on cut planes stays 100% transparent (never draws floating gray squares)
    if (!isTissueScalar(rawScalar) && segCol.a <= 0.05 && !hasSegOrgan && petEm.a <= 0.08) {
      return CutSurfaceEval(false, vec3<f32>(0.0), vec3<f32>(0.0));
    }
  }

  // Exact Window/Level clinical grayscale cross-section
  let wc = u.envParams.z;
  let ww = max(1e-3, u.envParams.w);
  let gray = clamp((rawScalar - (wc - ww * 0.5)) / ww, 0.0, 1.0);
  let linGray = pow(gray, 2.0) * 0.92;
  var sliceCol = vec3<f32>(linGray * 0.97, linGray * 0.99, linGray);

  // Blend co-registered PET SUV emission directly onto the cut face
  if (petEm.a > 0.0) {
    sliceCol = sliceCol * (1.0 - petEm.a * 0.35) + petEm.rgb * 0.85;
  }

  // Blend co-registered SEG anatomical mask onto the cut face
  if (segMode == 1u || segMode == 2u) {
    if (hasSegOrgan) {
      let segHit = sampleSegNearestVisible(clampedUvw);
      if (segHit.id > 0u) {
        let localA = clamp(segSm.y / max(0.08, segSm.x), 0.0, 1.0);
        let organFill = segHit.color * (0.56 + 0.44 * linGray);
        sliceCol = mix(sliceCol, organFill, clamp(0.42 + 0.48 * localA, 0.0, 0.90));
      }
    }
  } else if (segCol.a > 0.0) {
    sliceCol = mix(sliceCol, segCol.rgb * 0.88, clamp(segCol.a * 0.58, 0.0, 0.78));
  }

  // Subtle physical shading + inner-corner AO so slice feels embedded in 3D anatomy
  var n = safeNormalize(face.normal, -rayDir);
  if (dot(n, -rayDir) < 0.0) {
    n = -n;
  }
  let ndotl = max(0.0, dot(n, keyDir));
  var shade = 0.78 + 0.22 * ndotl;

  let cut = u.cutawayOrigin.xyz;
  let dCut = abs(clampedUvw - cut);
  if (u.cutawayFlags.x == 2u) {
    var cornerDist: f32 = 1.0;
    if (face.axis == 0u) {
      cornerDist = min(dCut.y, dCut.z);
    } else if (face.axis == 1u) {
      cornerDist = min(dCut.x, dCut.z);
    } else {
      cornerDist = min(dCut.x, dCut.y);
    }
    shade = shade * mix(0.88, 1.0, smoothstep(0.0, 0.045, cornerDist));
  }
  sliceCol = sliceCol * shade;

  // Subtle 1px inner geometric seam where the 3 orthogonal cut planes meet
  let seamWidth: f32 = 0.0024;
  if (u.cutawayFlags.x == 2u) {
    if (face.axis != 0u && dCut.x < seamWidth) {
      let w = 1.0 - smoothstep(0.0, seamWidth, dCut.x);
      sliceCol = mix(sliceCol, getPlaneAccentColor(0u) * 0.82, w * 0.44);
    }
    if (face.axis != 1u && dCut.y < seamWidth) {
      let w = 1.0 - smoothstep(0.0, seamWidth, dCut.y);
      sliceCol = mix(sliceCol, getPlaneAccentColor(1u) * 0.82, w * 0.44);
    }
    if (face.axis != 2u && dCut.z < seamWidth) {
      let w = 1.0 - smoothstep(0.0, seamWidth, dCut.z);
      sliceCol = mix(sliceCol, getPlaneAccentColor(2u) * 0.82, w * 0.44);
    }
  }

  return CutSurfaceEval(true, sliceCol, n);
}

// ---------------------------------------------------------------------------
// Procedural HDR Medical Studio IBL (3-Point Softbox Rig) & Dark-Room Backdrop
// ---------------------------------------------------------------------------
fn evalStudioEnvironment(dir: vec3<f32>) -> vec3<f32> {
  let keyDir = normalize(u.lightDir.xyz);
  let rimDir = normalize(vec3<f32>(-keyDir.x * 0.85, keyDir.y * 0.35 + 0.45, -keyDir.z * 0.85));
  let fillDir = normalize(vec3<f32>(-keyDir.z * 0.65, -keyDir.y * 0.25 + 0.35, keyDir.x * 0.65));

  // Soft studio overhead dome + cool slate horizon + subtle mauve clinical ambient tint
  let upDot = clamp(dot(dir, u.camUp.xyz) * 0.5 + 0.5, 0.0, 1.0);
  let baseDome = mix(vec3<f32>(0.07, 0.09, 0.13), vec3<f32>(0.38, 0.43, 0.52), upDot);

  // Overhead studio warm key softbox (broad wrap + crisp specular core)
  let keyAlign = max(0.0, dot(dir, keyDir));
  let keySoftbox = vec3<f32>(1.0, 0.96, 0.90) * (pow(keyAlign, 14.0) * 1.15 + pow(keyAlign, 72.0) * 2.2);

  // Soft lateral wrap fill
  let fillAlign = max(0.0, dot(dir, fillDir));
  let fillSoftbox = vec3<f32>(0.88, 0.82, 0.92) * pow(fillAlign, 6.0) * 0.42;

  // Cool medical cyan-blue rim strip
  let rimAlign = max(0.0, dot(dir, rimDir));
  let rimSoftbox = vec3<f32>(0.42, 0.72, 1.0) * (pow(rimAlign, 10.0) * 0.92 + pow(rimAlign, 48.0) * 1.1);

  return baseDome + keySoftbox + fillSoftbox + rimSoftbox;
}

fn evalBackdrop(uv: vec2<f32>) -> vec3<f32> {
  // Subtle radiology dark-room radial gradient
  let d = uv - vec2<f32>(0.5, 0.48);
  let r2 = dot(d, d);
  let centerCol = vec3<f32>(0.022, 0.027, 0.036);
  let edgeCol = vec3<f32>(0.006, 0.008, 0.012);
  return mix(centerCol, edgeCol, clamp(r2 * 1.9, 0.0, 1.0));
}

// ---------------------------------------------------------------------------
// Physically-Based Microfacet GGX BRDF & Henyey-Greenstein Phase Sampling
// ---------------------------------------------------------------------------
fn ggxDistribution(ndoth: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
  return a2 / max(1e-5, PI * denom * denom);
}

fn smithGeometry(ndotv: f32, ndotl: f32, alpha: f32) -> f32 {
  let k = (alpha + 1.0) * (alpha + 1.0) * 0.125;
  let gv = ndotv / max(1e-5, ndotv * (1.0 - k) + k);
  let gl = ndotl / max(1e-5, ndotl * (1.0 - k) + k);
  return gv * gl;
}

fn fresnelSchlick(cosTheta: f32, f0: vec3<f32>) -> vec3<f32> {
  let m = clamp(1.0 - cosTheta, 0.0, 1.0);
  let m2 = m * m;
  return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn evalSurfaceBRDF(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>, roughness: f32) -> vec3<f32> {
  let ndotl = max(0.0, dot(n, l));
  let ndotv = max(1e-4, dot(n, v));
  if (ndotl <= 0.0) {
    return vec3<f32>(0.0);
  }
  let h = safeNormalize(v + l, n);
  let ndoth = max(0.0, dot(n, h));
  let vdoth = max(0.0, dot(v, h));

  let alpha = roughness * roughness;
  let d = ggxDistribution(ndoth, alpha);
  let g = smithGeometry(ndotv, ndotl, roughness);
  let f = fresnelSchlick(vdoth, vec3<f32>(0.04));

  let spec = (d * g * f) / max(1e-4, 4.0 * ndotv * ndotl);
  let diff = (vec3<f32>(1.0) - f) * albedo * INV_PI;
  return (diff + spec) * ndotl;
}

fn evalHGPhase(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta);
  return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

// Biological dual-lobe phase function (forward scattering peak + subtle tissue backscatter)
fn evalDualHGPhase(cosTheta: f32, g: f32) -> f32 {
  return 0.82 * evalHGPhase(cosTheta, g) + 0.18 * evalHGPhase(cosTheta, -0.32);
}

fn buildOrthonormalBasis(n: vec3<f32>) -> mat3x3<f32> {
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), (abs(n.z) < 0.999));
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3<f32>(t, b, n);
}

fn sampleCosineHemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
  let r = sqrt(max(0.0, u1));
  let phi = 2.0 * PI * u2;
  let local = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
  return normalize(buildOrthonormalBasis(n) * local);
}

// Heitz (2018) GGX Visible Normal Distribution Function (VNDF) Importance Sampling
// Captures crisp wet-tissue, vascular, and bone specular highlights from studio HDR softboxes
fn sampleGGX_VNDF(n: vec3<f32>, viewDir: vec3<f32>, roughness: f32, u1: f32, u2: f32) -> vec3<f32> {
  let basis = buildOrthonormalBasis(n);
  let alpha = clamp(roughness * roughness, 0.02, 0.98);
  let vLocal = vec3<f32>(dot(viewDir, basis[0]), dot(viewDir, basis[1]), max(1e-4, dot(viewDir, basis[2])));

  let vh = normalize(vec3<f32>(alpha * vLocal.x, alpha * vLocal.y, vLocal.z));
  let lensq = vh.x * vh.x + vh.y * vh.y;
  let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), (lensq > 1e-7));
  let t2 = cross(vh, t1);

  let r = sqrt(max(0.0, u1));
  let phi = 2.0 * PI * u2;
  let p1 = r * cos(phi);
  var p2 = r * sin(phi);
  let s = 0.5 * (1.0 + vh.z);
  p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;

  let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
  let hLocal = normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(1e-4, nh.z)));
  let hWorld = normalize(basis * hLocal);
  return normalize(reflect(-viewDir, hWorld));
}

fn sampleHGDirection(inDir: vec3<f32>, g: f32, u1: f32, u2: f32) -> vec3<f32> {
  var cosTheta: f32;
  if (abs(g) < 1e-3) {
    cosTheta = 1.0 - 2.0 * u1;
  } else {
    let sqrTerm = (1.0 - g * g) / max(1e-4, 1.0 - g + 2.0 * g * u1);
    cosTheta = clamp((1.0 + g * g - sqrTerm * sqrTerm) / (2.0 * g), -1.0, 1.0);
  }
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let phi = 2.0 * PI * u2;
  let local = vec3<f32>(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
  return normalize(buildOrthonormalBasis(inDir) * local);
}

// ---------------------------------------------------------------------------
// True Unbiased Residual Ratio Tracking Shadow Transmittance via 8^3 Sub-Macrocell DDA
// ---------------------------------------------------------------------------
fn traceShadowTransmittance(
  originWorld: vec3<f32>,
  dirWorld: vec3<f32>,
  boxMin: vec3<f32>,
  boxMax: vec3<f32>,
  rng: ptr<function, u32>,
) -> f32 {
  let eff = getEffectiveClipBox(boxMin, boxMax);
  if (any(eff.maxB <= eff.minB + vec3<f32>(1e-5))) {
    return 1.0;
  }

  let roUvw = (u.worldToUvw * vec4<f32>(originWorld, 1.0)).xyz;
  let rdUvw = (u.worldToUvw * vec4<f32>(dirWorld, 0.0)).xyz;

  let hit = intersectClipBox(roUvw, rdUvw, eff.minB, eff.maxB);
  let tStart = max(hit.x, 0.25);
  let tEnd = hit.y;
  if (tEnd <= tStart) {
    return 1.0;
  }

  let gridScale = u.volumeDims.xyz * (1.0 / 8.0);
  let gridMax = vec3<i32>(u.subGridDims.xyz) - vec3<i32>(1);
  let densityScale = u.volAxisZ.w;

  var tCur = tStart;
  let gPos = (roUvw + rdUvw * tCur) * gridScale;
  let gDir = rdUvw * gridScale;

  var cell = clamp(vec3<i32>(floor(gPos)), vec3<i32>(0), gridMax);
  let stepDir = vec3<i32>(
    select(-1, 1, (gDir.x >= 0.0)),
    select(-1, 1, (gDir.y >= 0.0)),
    select(-1, 1, (gDir.z >= 0.0)),
  );

  var tMax = vec3<f32>(1e30);
  var tDelta = vec3<f32>(1e30);

  if (abs(gDir.x) > 1e-9) {
    let nb = f32(cell.x + select(0, 1, (gDir.x >= 0.0)));
    tMax.x = tCur + (nb - gPos.x) / gDir.x;
    tDelta.x = abs(1.0 / gDir.x);
  }
  if (abs(gDir.y) > 1e-9) {
    let nb = f32(cell.y + select(0, 1, (gDir.y >= 0.0)));
    tMax.y = tCur + (nb - gPos.y) / gDir.y;
    tDelta.y = abs(1.0 / gDir.y);
  }
  if (abs(gDir.z) > 1e-9) {
    let nb = f32(cell.z + select(0, 1, (gDir.z >= 0.0)));
    tMax.z = tCur + (nb - gPos.z) / gDir.z;
    tDelta.z = abs(1.0 / gDir.z);
  }

  var tr: f32 = 1.0;
  var totalSamples: i32 = 0;

  for (var ddaStep: i32 = 0; ddaStep < 160; ddaStep = ddaStep + 1) {
    let tCellExit = max(tCur, min(tEnd, min(tMax.x, min(tMax.y, tMax.z))));
    let mc = getMacrocell(cell);
    let sigmaMax = mc.x;

    if (sigmaMax > 1e-5) {
      // Exact analytical control transmittance across this 8^3 cell (sigmaC <= sigma(x) <= sigmaMax)
      // Disable analytical control if cutaway is active since cut-away space has zero density
      let sigmaC = select(0.0, clamp(mc.y, 0.0, sigmaMax), (u.cutawayFlags.x == 0u));
      let cellLen = max(0.0, tCellExit - tCur);
      if (sigmaC > 1e-5 && cellLen > 0.0) {
        tr = tr * exp(-sigmaC * cellLen);
        if (tr < 0.015) {
          return 0.0;
        }
      }

      // Unbiased residual ratio tracking on the tight residual bound sigmaR = sigmaMax - sigmaC
      let sigmaR = sigmaMax - sigmaC;
      if (sigmaR > 1e-5) {
        var tLocal = tCur;
        for (var s: i32 = 0; s < 24; s = s + 1) {
          let dt = -log(max(1e-6, 1.0 - randFloat(rng))) / sigmaR;
          tLocal = tLocal + dt;
          if (tLocal >= tCellExit) {
            break;
          }
          let uvw = roUvw + rdUvw * tLocal;
          if (isCutAway(uvw)) {
            continue;
          }
          let hu = sampleBrickedVolume(uvw);
          let med = evalMediumSample(uvw, hu);
          let sigma = med.opacity * densityScale;
          let resid = max(0.0, sigma - sigmaC);
          tr = tr * clamp(1.0 - resid / sigmaR, 0.0, 1.0);
          totalSamples = totalSamples + 1;
          if (tr < 0.015 || totalSamples >= 44) {
            return select(tr, 0.0, (tr < 0.015));
          }
        }
      }
    }

    if (tCellExit >= tEnd - 1e-4) {
      break;
    }

    // 3D Chebyshev empty-space leap across up to 16 empty 8^3 sub-macrocells
    if (sigmaMax <= 1e-5) {
      let skipK = i32(mc.y);
      if (skipK >= 2) {
        let tLeap = computeChebyshevSkipT(cell, skipK, tCur, tEnd, roUvw, rdUvw, gridScale, gDir);
        if (tLeap > tCellExit + 1e-4) {
          tCur = tLeap + 1e-4;
          if (tCur >= tEnd - 1e-4) {
            break;
          }
          let pNew = (roUvw + rdUvw * tCur) * gridScale;
          cell = vec3<i32>(floor(pNew));
          if (any(cell < vec3<i32>(0)) || any(cell > gridMax)) {
            break;
          }
          if (abs(gDir.x) > 1e-9) {
            tMax.x = tCur + (f32(cell.x + select(0, 1, (gDir.x >= 0.0))) - pNew.x) / gDir.x;
          }
          if (abs(gDir.y) > 1e-9) {
            tMax.y = tCur + (f32(cell.y + select(0, 1, (gDir.y >= 0.0))) - pNew.y) / gDir.y;
          }
          if (abs(gDir.z) > 1e-9) {
            tMax.z = tCur + (f32(cell.z + select(0, 1, (gDir.z >= 0.0))) - pNew.z) / gDir.z;
          }
          continue;
        }
      }
    }

    if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
      tCur = tMax.x;
      tMax.x = tMax.x + tDelta.x;
      cell.x = cell.x + stepDir.x;
    } else if (tMax.y <= tMax.z) {
      tCur = tMax.y;
      tMax.y = tMax.y + tDelta.y;
      cell.y = cell.y + stepDir.y;
    } else {
      tCur = tMax.z;
      tMax.z = tMax.z + tDelta.z;
      cell.z = cell.z + stepDir.z;
    }

    if (any(cell < vec3<i32>(0)) || any(cell > gridMax)) {
      break;
    }
  }

  return tr;
}

// ---------------------------------------------------------------------------
// Mode 0: Cinematic Engine v2 Volumetric Path Tracer
// (8^3 Mask-Aware DDA + Hit-Only Tricubic Normals + VNDF GGX + Chromatic SSS + STBN)
// ---------------------------------------------------------------------------
struct TraceResult {
  radiance: vec3<f32>,
  gbufNormal: vec3<f32>,
  gbufDepth: f32,
  primaryHitT: f32,
  primaryAlbedo: vec3<f32>,
  demodValid: bool,
};

fn traceVolumetricPath(
  rayOriginInit: vec3<f32>,
  rayDirInit: vec3<f32>,
  uvScreen: vec2<f32>,
  bnSeeds: vec4<f32>,
  rng: ptr<function, u32>,
) -> TraceResult {
  let boxMin = clamp(u.clipMin.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let boxMax = clamp(u.clipMax.xyz, boxMin + vec3<f32>(1e-4), vec3<f32>(1.0));
  let eff = getEffectiveClipBox(boxMin, boxMax);
  let effValid = all(eff.maxB > eff.minB + vec3<f32>(1e-5));
  let octBox = getOctantCutBox();
  let gridScale = u.volumeDims.xyz * (1.0 / 8.0);
  let gridMax = vec3<i32>(u.subGridDims.xyz) - vec3<i32>(1);

  let densityScale = u.volAxisZ.w;
  let brdfWeight = u.clipMin.w;
  let anisotropyG = clamp(u.clipMax.w, -0.88, 0.88);
  let keyDir = normalize(u.lightDir.xyz);
  let keyIntensity = u.lightDir.w;
  let ambientIntensity = u.envParams.x;
  let rimDir = normalize(vec3<f32>(-keyDir.x * 0.85, keyDir.y * 0.35 + 0.45, -keyDir.z * 0.85));
  let invDepthNorm = 1.0 / max(1.0, u.camUp.w * 4.0);

  var rayOrigin = rayOriginInit;
  var rayDir = rayDirInit;
  var throughput = vec3<f32>(1.0);
  var radiance = vec3<f32>(0.0);

  var gbufNormal = vec3<f32>(0.0);
  var gbufDepth: f32 = 0.0;
  var primaryHitT: f32 = 0.0;
  var primaryAlbedo = vec3<f32>(1.0);
  var demodValid = false;
  var recordedHit = false;
  var usedPrimaryBn = false;

  let maxBounces = i32(min(u.spectraFlags.z, 3u));
  let fastMode = u.spectraFlags.w == 1u;

  for (var bounce: i32 = 0; bounce <= maxBounces; bounce = bounce + 1) {
    let roUvw = (u.worldToUvw * vec4<f32>(rayOrigin, 1.0)).xyz;
    let rdUvw = (u.worldToUvw * vec4<f32>(rayDir, 0.0)).xyz;

    let hit = intersectClipBox(roUvw, rdUvw, eff.minB, eff.maxB);
    let tEnter = max(hit.x, 0.0);
    let tExit = hit.y;

    if (!effValid || tExit <= tEnter + 1e-4) {
      if (bounce == 0) {
        radiance = radiance + throughput * evalBackdrop(uvScreen);
      } else {
        radiance = radiance + throughput * evalStudioEnvironment(rayDir) * ambientIntensity;
      }
      break;
    }

    // Build 1 or 2 non-cut ray segments (quad mode subtracts the camera-facing octant box)
    var segStarts = array<f32, 2>(tEnter, 0.0);
    var segEnds = array<f32, 2>(tExit, 0.0);
    var segIsOctExit = array<bool, 2>(false, false);
    var segEnteredBox = array<bool, 2>(hit.x > 0.0, false);
    var segCount: i32 = 1;

    if (u.cutawayFlags.x == 2u) {
      let octHit = intersectClipBox(roUvw, rdUvw, octBox.minB, octBox.maxB);
      let oEnter = max(octHit.x, tEnter);
      let oExit = min(octHit.y, tExit);
      if (oExit > oEnter + 1e-5) {
        segCount = 0;
        if (oEnter > tEnter + 1e-4) {
          segStarts[segCount] = tEnter;
          segEnds[segCount] = oEnter;
          segIsOctExit[segCount] = false;
          segEnteredBox[segCount] = hit.x > 0.0;
          segCount = segCount + 1;
        }
        if (tExit > oExit + 1e-4) {
          segStarts[segCount] = oExit;
          segEnds[segCount] = tExit;
          segIsOctExit[segCount] = true;
          segEnteredBox[segCount] = false;
          segCount = segCount + 1;
        }
      }
    }

    if (segCount == 0) {
      if (bounce == 0) {
        radiance = radiance + throughput * evalBackdrop(uvScreen);
      } else {
        radiance = radiance + throughput * evalStudioEnvironment(rayDir) * ambientIntensity;
      }
      break;
    }

    var scattered = false;
    var hitPosWorld = vec3<f32>(0.0);
    var hitUvw = vec3<f32>(0.0);
    var hitT: f32 = 0.0;
    var hitMed = MediumSample(vec3<f32>(0.0), 0.0, 0.5, 0u, 0.0, vec3<f32>(0.0), false, false);

    for (var segIdx: i32 = 0; segIdx < segCount; segIdx = segIdx + 1) {
      let segT0 = segStarts[segIdx];
      let segT1 = segEnds[segIdx];

      // Embedded Cut-Plane Clinical Cross-Section Shading on primary ray entry across cut face
      if (bounce == 0 && u.cutawayFlags.y == 1u) {
        let faceUvw = roUvw + rdUvw * (segT0 + 1e-4);
        var cutFace: CutFaceInfo;
        if (segIsOctExit[segIdx]) {
          cutFace = detectOctantExitCutFace(faceUvw);
        } else {
          cutFace = detectBoxEntryCutFace(faceUvw, eff.minB, eff.maxB, segEnteredBox[segIdx]);
        }
        let cutEval = evalCutPlaneSurface(faceUvw, cutFace, rayDir, keyDir);
        if (cutEval.hit) {
          return TraceResult(
            radiance + throughput * cutEval.color,
            cutEval.normal,
            segT0 * invDepthNorm,
            segT0,
            vec3<f32>(1.0),
            false,
          );
        }
      }

      var tCur = segT0 + 1e-4;
      let gPos = (roUvw + rdUvw * tCur) * gridScale;
      let gDir = rdUvw * gridScale;

      var cell = clamp(vec3<i32>(floor(gPos)), vec3<i32>(0), gridMax);
      let stepDir = vec3<i32>(
        select(-1, 1, (gDir.x >= 0.0)),
        select(-1, 1, (gDir.y >= 0.0)),
        select(-1, 1, (gDir.z >= 0.0)),
      );

      var tMax = vec3<f32>(1e30);
      var tDelta = vec3<f32>(1e30);

      if (abs(gDir.x) > 1e-9) {
        let nb = f32(cell.x + select(0, 1, (gDir.x >= 0.0)));
        tMax.x = tCur + (nb - gPos.x) / gDir.x;
        tDelta.x = abs(1.0 / gDir.x);
      }
      if (abs(gDir.y) > 1e-9) {
        let nb = f32(cell.y + select(0, 1, (gDir.y >= 0.0)));
        tMax.y = tCur + (nb - gPos.y) / gDir.y;
        tDelta.y = abs(1.0 / gDir.y);
      }
      if (abs(gDir.z) > 1e-9) {
        let nb = f32(cell.z + select(0, 1, (gDir.z >= 0.0)));
        tMax.z = tCur + (nb - gPos.z) / gDir.z;
        tDelta.z = abs(1.0 / gDir.z);
      }

      for (var ddaStep: i32 = 0; ddaStep < 220; ddaStep = ddaStep + 1) {
        let tCellExit = max(tCur, min(segT1, min(tMax.x, min(tMax.y, tMax.z))));
        let mc = getMacrocell(cell);
        let sigmaMax = mc.x;

        if (sigmaMax > 1e-5) {
          var tLocal = tCur;
          for (var wStep: i32 = 0; wStep < 48; wStep = wStep + 1) {
            var uStep: f32;
            if (bounce == 0 && !usedPrimaryBn) {
              uStep = bnSeeds.z;
              usedPrimaryBn = true;
            } else {
              uStep = randFloat(rng);
            }
            let dt = -log(max(1e-6, 1.0 - uStep)) / sigmaMax;
            let tNext = min(tLocal + dt, tCellExit);
            let segLen = tNext - tLocal;

            // Single-pass PET emission integration along primary ray segments
            if (bounce == 0 && u.modeFlags.y == 1u && segLen > 1e-4) {
              let tMid = tLocal + segLen * randFloat(rng);
              let petUvwCheck = roUvw + rdUvw * tMid;
              if (!isCutAway(petUvwCheck)) {
                let petEm = samplePetEmission(petUvwCheck);
                if (petEm.a > 0.0) {
                  radiance = radiance + throughput * petEm.rgb * (0.045 * segLen);
                }
              }
            }

            tLocal = tLocal + dt;
            if (tLocal >= tCellExit) {
              break;
            }

            let sampleUvw = roUvw + rdUvw * tLocal;
            if (isCutAway(sampleUvw)) {
              continue;
            }
            let hu = sampleBrickedVolume(sampleUvw);
            let med = evalMediumSample(sampleUvw, hu);
            let sigma = med.opacity * densityScale;

            if (randFloat(rng) * sigmaMax < sigma) {
              scattered = true;
              hitT = tLocal;
              hitUvw = sampleUvw;
              hitPosWorld = rayOrigin + rayDir * tLocal;
              hitMed = med;
              break;
            }
          }
        }

        if (scattered || tCellExit >= tEndCheck(segT1)) {
          break;
        }

        // 3D Chebyshev empty-space leap across up to 16 empty 8^3 sub-macrocells
        if (sigmaMax <= 1e-5) {
          let skipK = i32(mc.y);
          if (skipK >= 2) {
            let tLeap = computeChebyshevSkipT(cell, skipK, tCur, segT1, roUvw, rdUvw, gridScale, gDir);
            if (tLeap > tCellExit + 1e-4) {
              tCur = tLeap + 1e-4;
              if (tCur >= tEndCheck(segT1)) {
                break;
              }
              let pNew = (roUvw + rdUvw * tCur) * gridScale;
              cell = vec3<i32>(floor(pNew));
              if (any(cell < vec3<i32>(0)) || any(cell > gridMax)) {
                break;
              }
              if (abs(gDir.x) > 1e-9) {
                tMax.x = tCur + (f32(cell.x + select(0, 1, (gDir.x >= 0.0))) - pNew.x) / gDir.x;
              }
              if (abs(gDir.y) > 1e-9) {
                tMax.y = tCur + (f32(cell.y + select(0, 1, (gDir.y >= 0.0))) - pNew.y) / gDir.y;
              }
              if (abs(gDir.z) > 1e-9) {
                tMax.z = tCur + (f32(cell.z + select(0, 1, (gDir.z >= 0.0))) - pNew.z) / gDir.z;
              }
              continue;
            }
          }
        }

        if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
          tCur = tMax.x;
          tMax.x = tMax.x + tDelta.x;
          cell.x = cell.x + stepDir.x;
        } else if (tMax.y <= tMax.z) {
          tCur = tMax.y;
          tMax.y = tMax.y + tDelta.y;
          cell.y = cell.y + stepDir.y;
        } else {
          tCur = tMax.z;
          tMax.z = tMax.z + tDelta.z;
          cell.z = cell.z + stepDir.z;
        }

        if (any(cell < vec3<i32>(0)) || any(cell > gridMax)) {
          break;
        }
      }

      if (scattered) {
        break;
      }
    }

    if (!scattered) {
      if (bounce == 0) {
        radiance = radiance + throughput * evalBackdrop(uvScreen);
      } else {
        radiance = radiance + throughput * evalStudioEnvironment(rayDir) * ambientIntensity;
      }
      break;
    }

    // Real scattering event: hit-only 8-fetch tricubic B-spline gradient (6-tap central diff during fast mobile drag)
    var gradWorld: vec3<f32>;
    if (fastMode) {
      gradWorld = computeGradientWorld(hitUvw);
    } else {
      gradWorld = computeTricubicGradientWorld(hitUvw);
    }
    let gradMag = length(gradWorld);
    var normal = select(-rayDir, -gradWorld / gradMag, (gradMag > 1e-4));
    if (hitMed.isIsolatedOrgan) {
      normal = blendOrganNormal(hitUvw, normal, gradMag, hitMed.segId);
    } else if (u.spectraFlags.x == 1u) {
      normal = blendSoftPostCsfNormal(hitUvw, normal, gradMag);
    }
    if (dot(normal, -rayDir) < 0.0) {
      normal = -normal;
    }

    // Apply SEG anatomical highlight modulation / Fresnel rim accents
    var albedo = hitMed.albedo;
    let fres = pow(clamp(1.0 - max(0.0, dot(normal, -rayDir)), 0.0, 1.0), 2.2);
    if (hitMed.isIsolatedOrgan) {
      radiance = radiance + throughput * hitMed.segColor * (0.06 + 0.24 * fres) * mix(0.65, 1.0, hitMed.segAlpha);
    } else if (hitMed.isGlassShell) {
      let glassFres = pow(clamp(1.0 - max(0.0, dot(normal, -rayDir)), 0.0, 1.0), 3.0);
      radiance = radiance + throughput * vec3<f32>(0.62, 0.74, 0.90) * (0.14 * glassFres * ambientIntensity);
    } else if (hitMed.segAlpha > 0.0) {
      let blendW = clamp(hitMed.segAlpha * 0.78, 0.0, 0.92);
      albedo = mix(albedo, hitMed.segColor, blendW);
      radiance = radiance + throughput * hitMed.segColor * hitMed.segAlpha * (0.12 + 0.35 * fres);
    }

    // Record primary hit pseudo-G-buffer & albedo for temporal reprojection + albedo-demodulated SVGF
    if (!recordedHit) {
      gbufNormal = normal;
      gbufDepth = hitT * invDepthNorm;
      primaryHitT = hitT;
      primaryAlbedo = clamp(albedo, vec3<f32>(0.08), vec3<f32>(1.0));
      demodValid = !hitMed.isGlassShell;
      recordedHit = true;
    }

    // Gradient-weighted hybrid BRDF probability (scale-invariant across CT HU and MR intensities)
    let domainSpan = max(1.0, u.volAxisY.w - u.volAxisX.w);
    var pBrdf = clamp((gradMag / domainSpan) * 46.0, 0.0, 1.0) * brdfWeight;
    if (hitMed.isIsolatedOrgan) {
      let organBrdfFloor = mix(0.42, 0.88, hitMed.segAlpha) * max(brdfWeight, 0.55);
      pBrdf = max(pBrdf, clamp(organBrdfFloor, 0.0, 0.95));
    }

    // Direct illumination via Next-Event Estimation + 3D Volumetric Shadow & AO Cache:
    //  - Bounce 0 (settled, spp >= 3): exact unbiased Residual Ratio Tracking shadows
    //  - Bounce 0 (interactive, spp <= 2) & Indirect bounces (bounce >= 1): 1-tap hardware-trilinear shadow cache
    //  - True 3D 6-direction volumetric AO (.g) & rim self-shadowing (.b) on all hits
    let sc = textureSampleLevel(shadowCacheTex, linearSampler, hitUvw, 0.0);
    var shadowTr: f32;
    if (bounce == 0 && u.screenInfo.z > 2u) {
      shadowTr = traceShadowTransmittance(hitPosWorld, keyDir, boxMin, boxMax, rng);
    } else {
      shadowTr = clamp(sc.r, 0.0, 1.0);
    }
    let volAo = clamp(sc.g, 0.08, 1.0);
    let rimTr = clamp(sc.b, 0.0, 1.0);
    let viewDir = -rayDir;

    let keyColor = vec3<f32>(1.0, 0.96, 0.90) * (keyIntensity * 2.4);
    let rimColor = vec3<f32>(0.45, 0.72, 1.0) * (ambientIntensity * 0.95 * mix(0.22, 1.0, rimTr));

    let brdfKey = evalSurfaceBRDF(normal, viewDir, keyDir, albedo, hitMed.roughness) * keyColor * shadowTr;
    let brdfRim = evalSurfaceBRDF(normal, viewDir, rimDir, albedo, min(0.95, hitMed.roughness + 0.15)) * rimColor;

    // Dual-lobe biological phase function for richer forward + subtle tissue backscatter
    let phaseKey = evalDualHGPhase(dot(rayDir, keyDir), anisotropyG) * albedo * keyColor * shadowTr * 1.65;
    let phaseRim = evalDualHGPhase(dot(rayDir, rimDir), anisotropyG) * albedo * rimColor * 1.2;

    let directLighting = mix(phaseKey + phaseRim, brdfKey + brdfRim, pBrdf);
    // Boost studio wrap slightly on 0-bounce mobile interactive frames so drag brightness matches settled PT
    let ambGain = select(0.24, 0.34, (maxBounces == 0));
    let ambientFill = albedo * evalStudioEnvironment(normal) * (ambientIntensity * ambGain * mix(0.28, 1.0, volAo));

    radiance = radiance + throughput * (directLighting + ambientFill);

    if (bounce >= maxBounces) {
      break;
    }

    // Sample indirect bounce: Fresnel-weighted VNDF GGX Specular vs Cosine Diffuse vs HG Phase
    let u1 = select(randFloat(rng), bnSeeds.w, (bounce == 0));
    let u2 = randFloat(rng);
    let bounceChoice = randFloat(rng);
    var nextDir: vec3<f32>;

    if (bounceChoice < pBrdf) {
      let ndotv = clamp(dot(normal, viewDir), 0.0, 1.0);
      let fresSpec = clamp(0.10 + 0.65 * pow(1.0 - ndotv, 4.0), 0.10, 0.78);
      let pSpec = fresSpec * (1.0 - 0.58 * hitMed.roughness);

      if (randFloat(rng) < pSpec) {
        // Crisp GGX VNDF specular reflection (wet vessels, cortex, bone sheen)
        nextDir = sampleGGX_VNDF(normal, viewDir, hitMed.roughness, u1, u2);
        if (dot(nextDir, normal) <= 0.0) {
          nextDir = sampleCosineHemisphere(normal, u1, u2);
        }
        let specTint = mix(vec3<f32>(0.92), albedo, 0.22);
        throughput = throughput * clamp(specTint, vec3<f32>(0.05), vec3<f32>(0.94));
      } else {
        // Diffuse + subtle subsurface bleed on soft tissue
        nextDir = sampleCosineHemisphere(normal, u1, u2);
        throughput = throughput * clamp(albedo, vec3<f32>(0.02), vec3<f32>(0.94));
      }
    } else {
      // Volumetric multiple scattering with biologically grounded chromatic subsurface tint
      // (red ~650 nm wavelengths scatter deeper through hemoglobin-rich tissue than blue/green)
      nextDir = sampleHGDirection(rayDir, anisotropyG, u1, u2);
      let warmOrganic = clamp((albedo.r - albedo.b) * 2.2, 0.0, 1.0) * select(1.0, 0.0, hitMed.isGlassShell);
      let sssShift = mix(vec3<f32>(1.0), vec3<f32>(1.13, 0.90, 0.80), warmOrganic * 0.65);
      throughput = throughput * clamp(albedo * sssShift, vec3<f32>(0.02), vec3<f32>(0.95));
    }

    // Russian roulette termination after first bounce
    if (bounce >= 1) {
      let maxComp = max(throughput.r, max(throughput.g, throughput.b));
      let pSurvive = clamp(maxComp, 0.08, 0.92);
      if (randFloat(rng) > pSurvive) {
        break;
      }
      throughput = throughput / pSurvive;
    }

    rayOrigin = hitPosWorld + nextDir * 0.08;
    rayDir = nextDir;
  }

  return TraceResult(radiance, gbufNormal, gbufDepth, primaryHitT, primaryAlbedo, demodValid);
}

fn tEndCheck(tExit: f32) -> f32 {
  return tExit - 1e-4;
}

// ---------------------------------------------------------------------------
// Mode 1: High-Speed Front-to-Back Direct Volume Rendering (DVR + Blinn-Phong + AO + PET)
// ---------------------------------------------------------------------------
fn traceDVR(
  rayOrigin: vec3<f32>,
  rayDir: vec3<f32>,
  uvScreen: vec2<f32>,
  rng: ptr<function, u32>,
) -> TraceResult {
  let boxMin = clamp(u.clipMin.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let boxMax = clamp(u.clipMax.xyz, boxMin + vec3<f32>(1e-4), vec3<f32>(1.0));
  let eff = getEffectiveClipBox(boxMin, boxMax);
  if (any(eff.maxB <= eff.minB + vec3<f32>(1e-5))) {
    return TraceResult(evalBackdrop(uvScreen), vec3<f32>(0.0), 0.0, 0.0, vec3<f32>(1.0), false);
  }

  let roUvw = (u.worldToUvw * vec4<f32>(rayOrigin, 1.0)).xyz;
  let rdUvw = (u.worldToUvw * vec4<f32>(rayDir, 0.0)).xyz;

  let hit = intersectClipBox(roUvw, rdUvw, eff.minB, eff.maxB);
  let tEnter = max(hit.x, 0.0);
  let tExit = hit.y;
  if (tExit <= tEnter + 1e-4) {
    return TraceResult(evalBackdrop(uvScreen), vec3<f32>(0.0), 0.0, 0.0, vec3<f32>(1.0), false);
  }

  let gridScale = u.volumeDims.xyz * (1.0 / 8.0);
  let gridMax = vec3<i32>(u.subGridDims.xyz) - vec3<i32>(1);
  let densityScale = u.volAxisZ.w;
  let keyDir = normalize(u.lightDir.xyz);
  let keyIntensity = u.lightDir.w;
  let ambientIntensity = u.envParams.x;
  let rimDir = normalize(vec3<f32>(-keyDir.x * 0.85, keyDir.y * 0.35 + 0.45, -keyDir.z * 0.85));
  let stepMm = max(u.volumeDims.w * 1.25, 0.72);
  let invDepthNorm = 1.0 / max(1.0, u.camUp.w * 4.0);
  let usePreintDvr =
    (getSegMaskMode() == 0u) &&
    (u.spectraFlags.x == 0u) &&
    (u.wandFlags.x <= 0.5) &&
    (max(max(u.geomBoost.x, u.geomBoost.y), max(u.geomBoost.z, u.geomBoost.w)) <= 0.01);

  var segStarts = array<f32, 2>(tEnter, 0.0);
  var segEnds = array<f32, 2>(tExit, 0.0);
  var segIsOctExit = array<bool, 2>(false, false);
  var segEnteredBox = array<bool, 2>(hit.x > 0.0, false);
  var segCount: i32 = 1;

  if (u.cutawayFlags.x == 2u) {
    let octBox = getOctantCutBox();
    let octHit = intersectClipBox(roUvw, rdUvw, octBox.minB, octBox.maxB);
    let oEnter = max(octHit.x, tEnter);
    let oExit = min(octHit.y, tExit);
    if (oExit > oEnter + 1e-5) {
      segCount = 0;
      if (oEnter > tEnter + 1e-4) {
        segStarts[segCount] = tEnter;
        segEnds[segCount] = oEnter;
        segIsOctExit[segCount] = false;
        segEnteredBox[segCount] = hit.x > 0.0;
        segCount = segCount + 1;
      }
      if (tExit > oExit + 1e-4) {
        segStarts[segCount] = oExit;
        segEnds[segCount] = tExit;
        segIsOctExit[segCount] = true;
        segEnteredBox[segCount] = false;
        segCount = segCount + 1;
      }
    }
  }

  var accumColor = vec3<f32>(0.0);
  var accumAlpha: f32 = 0.0;
  var gbufNormal = vec3<f32>(0.0);
  var gbufDepth: f32 = 0.0;
  var recordedHit = false;

  for (var segIdx: i32 = 0; segIdx < segCount; segIdx = segIdx + 1) {
    let segT0 = segStarts[segIdx];
    let segT1 = segEnds[segIdx];

    if (u.cutawayFlags.y == 1u) {
      let faceUvw = roUvw + rdUvw * (segT0 + 1e-4);
      var cutFace: CutFaceInfo;
      if (segIsOctExit[segIdx]) {
        cutFace = detectOctantExitCutFace(faceUvw);
      } else {
        cutFace = detectBoxEntryCutFace(faceUvw, eff.minB, eff.maxB, segEnteredBox[segIdx]);
      }
      let cutEval = evalCutPlaneSurface(faceUvw, cutFace, rayDir, keyDir);
      if (cutEval.hit) {
        accumColor = accumColor + (1.0 - accumAlpha) * cutEval.color;
        if (!recordedHit) {
          gbufNormal = cutEval.normal;
          gbufDepth = segT0 * invDepthNorm;
          recordedHit = true;
        }
        return TraceResult(accumColor, gbufNormal, gbufDepth, segT0, vec3<f32>(1.0), false);
      }
    }

    var tCur = segT0 + 1e-4;
    let gPos = (roUvw + rdUvw * tCur) * gridScale;
    let gDir = rdUvw * gridScale;
    var cell = clamp(vec3<i32>(floor(gPos)), vec3<i32>(0), gridMax);

    let stepDir = vec3<i32>(
      select(-1, 1, gDir.x >= 0.0),
      select(-1, 1, gDir.y >= 0.0),
      select(-1, 1, gDir.z >= 0.0),
    );

    var tMax = vec3<f32>(1e30);
    var tDelta = vec3<f32>(1e30);
    if (abs(gDir.x) > 1e-9) {
      tMax.x = tCur + (f32(cell.x + select(0, 1, gDir.x >= 0.0)) - gPos.x) / gDir.x;
      tDelta.x = abs(1.0 / gDir.x);
    }
    if (abs(gDir.y) > 1e-9) {
      tMax.y = tCur + (f32(cell.y + select(0, 1, gDir.y >= 0.0)) - gPos.y) / gDir.y;
      tDelta.y = abs(1.0 / gDir.y);
    }
    if (abs(gDir.z) > 1e-9) {
      tMax.z = tCur + (f32(cell.z + select(0, 1, gDir.z >= 0.0)) - gPos.z) / gDir.z;
      tDelta.z = abs(1.0 / gDir.z);
    }

    for (var ddaStep: i32 = 0; ddaStep < 220; ddaStep = ddaStep + 1) {
      let tCellExit = max(tCur, min(segT1, min(tMax.x, min(tMax.y, tMax.z))));
      let mc = getMacrocell(cell);
      let sigmaMax = mc.x;

      if (sigmaMax > 1e-5) {
        var tLocal = tCur + randFloat(rng) * stepMm;
        var hasPrevScalar = false;
        var prevScalar: f32 = 0.0;
        for (var s: i32 = 0; s < 120; s = s + 1) {
          if (tLocal >= tCellExit) {
            break;
          }
          let uvw = roUvw + rdUvw * tLocal;
          if (isCutAway(uvw)) {
            hasPrevScalar = false;
            tLocal = tLocal + stepMm;
            continue;
          }

          // Additive PET emission along DVR ray
          if (u.modeFlags.y == 1u) {
            let petEm = samplePetEmission(uvw);
            if (petEm.a > 0.0) {
              accumColor = accumColor + (1.0 - accumAlpha) * petEm.rgb * (0.045 * stepMm);
            }
          }

          let hu = sampleBrickedVolume(uvw);
          var med: MediumSample;
          if (usePreintDvr) {
            let sFront = select(hu, prevScalar, hasPrevScalar);
            let preTf = samplePreintegratedTF(sFront, hu);
            let segCol = sampleSegColor(uvw);
            med = MediumSample(preTf.albedo, preTf.opacity, preTf.roughness, 0u, segCol.a, segCol.rgb, false, false);
          } else {
            med = evalMediumSample(uvw, hu);
          }
          prevScalar = hu;
          hasPrevScalar = true;

          let alpha = 1.0 - exp(-med.opacity * densityScale * stepMm);

          if (alpha > 0.002) {
            let gradWorld = computeTricubicGradientWorld(uvw);
            let gradMag = length(gradWorld);
            var n = select(-rayDir, -gradWorld / gradMag, (gradMag > 1e-4));
            if (med.isIsolatedOrgan) {
              n = blendOrganNormal(uvw, n, gradMag, med.segId);
            } else if (u.spectraFlags.x == 1u) {
              n = blendSoftPostCsfNormal(uvw, n, gradMag);
            }
            if (dot(n, -rayDir) < 0.0) {
              n = -n;
            }

            if (!recordedHit && accumAlpha + (1.0 - accumAlpha) * alpha > 0.12) {
              gbufNormal = n;
              gbufDepth = tLocal * invDepthNorm;
              recordedHit = true;
            }

            var albedo = med.albedo;
            if (!med.isIsolatedOrgan && !med.isGlassShell && med.segAlpha > 0.0) {
              albedo = mix(albedo, med.segColor, clamp(med.segAlpha * 0.78, 0.0, 0.92));
            }

            // 1-tap hardware-trilinear 3D Volumetric Shadow + AO + Rim self-shadowing
            let sc = textureSampleLevel(shadowCacheTex, linearSampler, uvw, 0.0);
            let keyShadow = clamp(sc.r, 0.0, 1.0);
            let volAo = clamp(sc.g, 0.12, 1.0);
            let rimTr = clamp(sc.b, 0.0, 1.0);

            // Blinn-Phong + 3D volumetric AO + self-shadowed studio rim
            let v = -rayDir;
            let h = safeNormalize(keyDir + v, n);
            let ndotl = max(0.0, dot(n, keyDir));
            let ndoth = max(0.0, dot(n, h));
            let shininess = mix(96.0, 8.0, med.roughness);
            let spec = pow(ndoth, shininess) * (1.0 - med.roughness * 0.7) * 0.65;
            let rim = pow(clamp(1.0 - max(0.0, dot(n, v)), 0.0, 1.0), 2.5) * max(0.0, dot(n, rimDir) * 0.5 + 0.5);

            var gradFactor = clamp(gradMag * 0.015, 0.0, 1.0);
            if (med.isIsolatedOrgan) {
              gradFactor = max(gradFactor, mix(0.55, 0.92, med.segAlpha));
            }
            let diffuse = albedo * (0.30 * ambientIntensity * mix(0.32, 1.0, volAo) + 0.98 * keyIntensity * ndotl * keyShadow);
            let lit = diffuse + vec3<f32>(1.0, 0.96, 0.92) * (spec * keyIntensity * keyShadow * gradFactor)
                    + vec3<f32>(0.42, 0.68, 1.0) * (rim * ambientIntensity * 0.55 * mix(0.22, 1.0, rimTr));

            var shaded = mix(albedo * (0.45 * ambientIntensity * mix(0.35, 1.0, volAo) + 0.55 * keyIntensity * keyShadow), lit, gradFactor);
            if (med.isGlassShell) {
              let glassFres = pow(clamp(1.0 - max(0.0, dot(n, v)), 0.0, 1.0), 2.6);
              shaded = shaded + vec3<f32>(0.58, 0.72, 0.90) * (0.28 * glassFres * ambientIntensity);
            }
            accumColor = accumColor + (1.0 - accumAlpha) * shaded * alpha;
            accumAlpha = accumAlpha + (1.0 - accumAlpha) * alpha;

            if (accumAlpha > 0.985) {
              break;
            }
          }
          tLocal = tLocal + stepMm;
        }
      }

      if (accumAlpha > 0.985 || tCellExit >= segT1 - 1e-4) {
        break;
      }

      // 3D Chebyshev empty-space leap across up to 16 empty 8^3 sub-macrocells
      if (sigmaMax <= 1e-5) {
        let skipK = i32(mc.y);
        if (skipK >= 2) {
          let tLeap = computeChebyshevSkipT(cell, skipK, tCur, segT1, roUvw, rdUvw, gridScale, gDir);
          if (tLeap > tCellExit + 1e-4) {
            tCur = tLeap + 1e-4;
            if (tCur >= segT1 - 1e-4) {
              break;
            }
            let pNew = (roUvw + rdUvw * tCur) * gridScale;
            cell = vec3<i32>(floor(pNew));
            if (any(cell < vec3<i32>(0)) || any(cell > gridMax)) {
              break;
            }
            if (abs(gDir.x) > 1e-9) {
              tMax.x = tCur + (f32(cell.x + select(0, 1, (gDir.x >= 0.0))) - pNew.x) / gDir.x;
            }
            if (abs(gDir.y) > 1e-9) {
              tMax.y = tCur + (f32(cell.y + select(0, 1, (gDir.y >= 0.0))) - pNew.y) / gDir.y;
            }
            if (abs(gDir.z) > 1e-9) {
              tMax.z = tCur + (f32(cell.z + select(0, 1, (gDir.z >= 0.0))) - pNew.z) / gDir.z;
            }
            continue;
          }
        }
      }

      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        tCur = tMax.x;
        tMax.x = tMax.x + tDelta.x;
        cell.x = cell.x + stepDir.x;
      } else if (tMax.y <= tMax.z) {
        tCur = tMax.y;
        tMax.y = tMax.y + tDelta.y;
        cell.y = cell.y + stepDir.y;
      } else {
        tCur = tMax.z;
        tMax.z = tMax.z + tDelta.z;
        cell.z = cell.z + stepDir.z;
      }

      if (any(cell < vec3<i32>(0)) || any(cell > gridMax)) {
        break;
      }
    }

    if (accumAlpha > 0.985) {
      break;
    }
  }

  let bg = evalBackdrop(uvScreen);
  return TraceResult(accumColor + (1.0 - accumAlpha) * bg, gbufNormal, gbufDepth, 0.0, vec3<f32>(1.0), false);
}

// ---------------------------------------------------------------------------
// Mode 2: Maximum Intensity Projection (MIP + PET Fusion)
// ---------------------------------------------------------------------------
fn traceMIP(
  rayOrigin: vec3<f32>,
  rayDir: vec3<f32>,
  uvScreen: vec2<f32>,
  rng: ptr<function, u32>,
) -> TraceResult {
  let boxMin = clamp(u.clipMin.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let boxMax = clamp(u.clipMax.xyz, boxMin + vec3<f32>(1e-4), vec3<f32>(1.0));
  let eff = getEffectiveClipBox(boxMin, boxMax);
  if (any(eff.maxB <= eff.minB + vec3<f32>(1e-5))) {
    return TraceResult(evalBackdrop(uvScreen), vec3<f32>(0.0), 0.0, 0.0, vec3<f32>(1.0), false);
  }

  let roUvw = (u.worldToUvw * vec4<f32>(rayOrigin, 1.0)).xyz;
  let rdUvw = (u.worldToUvw * vec4<f32>(rayDir, 0.0)).xyz;

  let hit = intersectClipBox(roUvw, rdUvw, eff.minB, eff.maxB);
  let tEnter = max(hit.x, 0.0);
  let tExit = hit.y;
  if (tExit <= tEnter + 1e-4) {
    return TraceResult(evalBackdrop(uvScreen), vec3<f32>(0.0), 0.0, 0.0, vec3<f32>(1.0), false);
  }

  let stepMm = max(u.volumeDims.w * 0.9, 0.6);
  let segMode = getSegMaskMode();
  let wc = u.envParams.z;
  let ww = max(1.0, u.envParams.w);

  var t = tEnter + randFloat(rng) * stepMm;
  var maxScalar: f32 = -1e9;
  var maxSuvNorm: f32 = 0.0;
  var maxPetCol = vec3<f32>(0.0);
  var maxOrganScore: f32 = 0.0;
  var maxOrganCol = vec3<f32>(0.0);
  var maxDepth: f32 = 0.0;

  for (var i: i32 = 0; i < 640; i = i + 1) {
    if (t >= tExit) {
      break;
    }
    let uvw = roUvw + rdUvw * t;
    if (!isCutAway(uvw)) {
      let s = sampleBrickedVolume(uvw);
      if (segMode == 0u) {
        if (s > maxScalar) {
          maxScalar = s;
          maxDepth = t;
        }
      } else {
        let seg = sampleSegRaw(uvw);
        if (seg.id > 0u && seg.alpha > 0.005) {
          let rawNorm = clamp((s - (wc - ww * 0.5)) / ww, 0.0, 1.0);
          let organScore = seg.alpha * (0.65 + 0.35 * rawNorm);
          if (organScore > maxOrganScore) {
            maxOrganScore = organScore;
            maxOrganCol = seg.color * (0.68 + 0.42 * rawNorm) * clamp(seg.alpha, 0.18, 1.0);
            maxDepth = t;
          }
        } else if (segMode == 2u) {
          if (s > maxScalar) {
            maxScalar = s;
            if (maxOrganScore <= 0.0) {
              maxDepth = t;
            }
          }
        }
      }
      if (u.modeFlags.y == 1u) {
        let petEm = samplePetEmission(uvw);
        if (petEm.a > maxSuvNorm) {
          maxSuvNorm = petEm.a;
          maxPetCol = petEm.rgb;
        }
      }
    }
    t = t + stepMm;
  }

  // Map MIP scalar via clinical window/level and apply segMaskMode compositing
  let vNorm = clamp((maxScalar - (wc - ww * 0.5)) / ww, 0.0, 1.0);
  var col = vec3<f32>(0.0);
  if (segMode == 0u) {
    col = vec3<f32>(vNorm * 0.95, vNorm * 0.97, vNorm);
  } else if (segMode == 1u) {
    col = maxOrganCol;
  } else {
    let glassMip = vec3<f32>(0.68, 0.74, 0.84) * (vNorm * 0.24);
    col = max(glassMip, maxOrganCol);
  }

  if (maxSuvNorm > 0.01) {
    col = col * (1.0 - maxSuvNorm * 0.45) + maxPetCol * 0.95;
  }

  let invDepthNorm = 1.0 / max(1.0, u.camUp.w * 4.0);
  return TraceResult(max(col, evalBackdrop(uvScreen)), -rayDir, maxDepth * invDepthNorm, maxDepth, vec3<f32>(1.0), false);
}

// ---------------------------------------------------------------------------
// Main Compute Entry Point (8x8 workgroup, STBN + Temporal Reprojection + Albedo G-Buf)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let width = u.screenInfo.x;
  let height = u.screenInfo.y;
  if (gid.x >= width || gid.y >= height) {
    return;
  }

  let px = vec2<i32>(i32(gid.x), i32(gid.y));
  let sampleCount = max(1u, u.screenInfo.z);
  let frameIndex = u.screenInfo.w;

  var rng = pcgHash(gid.x * 1973u + gid.y * 9277u + frameIndex * 26699u + 911u);

  // Spatiotemporal Blue Noise (32x32 blue-noise tile + Roberts R2 / Golden-Ratio temporal shift)
  let bnRaw = textureLoad(blueNoiseTex, vec2<i32>(px.x & 31, px.y & 31), 0);
  let fIdx = f32(frameIndex & 255u);
  let bnSeeds = fract(bnRaw + fIdx * vec4<f32>(0.7548776662, 0.5698402910, 0.6180339887, 0.3819660113));

  // Sub-pixel blue-noise jitter for low-discrepancy anti-aliased convergence
  let jitter = select(
    bnSeeds.xy,
    vec2<f32>(0.5, 0.5),
    (u.modeFlags.x == 2u && sampleCount == 1u),
  );
  let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + jitter) / vec2<f32>(f32(width), f32(height));

  // Camera primary ray in world mm space
  let ndcX = uv.x * 2.0 - 1.0;
  let ndcY = 1.0 - uv.y * 2.0;
  let tanHalfFov = u.camPos.w;
  let aspect = u.camRight.w;

  let rayDir = normalize(
    u.camForward.xyz +
    u.camRight.xyz * (ndcX * aspect * tanHalfFov) +
    u.camUp.xyz * (ndcY * tanHalfFov),
  );
  let rayOrigin = u.camPos.xyz;

  var res: TraceResult;
  if (SPEC_RENDER_MODE == 0u) {
    res = traceVolumetricPath(rayOrigin, rayDir, uv, bnSeeds, &rng);
  } else if (SPEC_RENDER_MODE == 1u) {
    res = traceDVR(rayOrigin, rayDir, uv, &rng);
  } else {
    res = traceMIP(rayOrigin, rayDir, uv, &rng);
  }

  // Clamp extreme fireflies gracefully while preserving crisp HDR highlights
  let safeRadiance = clamp(res.radiance, vec3<f32>(0.0), vec3<f32>(16.0));

  var outColor = safeRadiance;
  var outHistory: f32 = f32(sampleCount);

  if (sampleCount > 1u) {
    // Stationary progressive unbiased running average
    let prev = textureLoad(accumIn, px, 0);
    let weight = 1.0 / f32(sampleCount);
    outColor = mix(prev.rgb, safeRadiance, weight);
    outHistory = f32(sampleCount);
  } else if (u.temporalParams.x > 0.5 && u.modeFlags.x == 0u && res.primaryHitT > 1e-4) {
    // Volumetric Temporal Reprojection during interactive orbit/pan/zoom
    let hitWorld = rayOrigin + rayDir * res.primaryHitT;
    let prevClip = u.prevViewProj * vec4<f32>(hitWorld, 1.0);
    if (prevClip.w > 1e-4) {
      let prevNdc = prevClip.xy / prevClip.w;
      let prevUv = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      if (prevUv.x >= 0.002 && prevUv.x <= 0.998 && prevUv.y >= 0.002 && prevUv.y <= 0.998) {
        let prevW = max(1.0, u.temporalParams.y);
        let prevH = max(1.0, u.temporalParams.z);
        let prevMax = vec2<i32>(i32(prevW) - 1, i32(prevH) - 1);
        let prevPx = clamp(vec2<i32>(floor(prevUv * vec2<f32>(prevW, prevH))), vec2<i32>(0), prevMax);
        let prevGbuf = textureLoad(prevGbufIn, prevPx, 0);
        let prevDepth = prevGbuf.w;
        let prevNorm = prevGbuf.xyz;

        // Disocclusion rejection via normal alignment & relative depth coherence
        let depthDiff = abs(prevDepth - res.gbufDepth) / max(0.04, res.gbufDepth);
        let normDot = dot(prevNorm, res.gbufNormal);
        if (prevDepth > 1e-5 && normDot > 0.72 && depthDiff < 0.14) {
          let prevAcc = textureLoad(accumIn, prevPx, 0);
          if (prevAcc.a >= 0.5) {
            let reprojHist = min(prevAcc.a + 1.0, 6.0);
            let alphaBlend = max(0.24, 1.0 / reprojHist);
            outColor = mix(prevAcc.rgb, safeRadiance, alphaBlend);
            outHistory = reprojHist;
          }
        }
      }
    }
  }

  textureStore(accumOut, px, vec4<f32>(outColor, outHistory));
  textureStore(gbufOut, px, vec4<f32>(res.gbufNormal, res.gbufDepth));
  textureStore(albedoOut, px, vec4<f32>(res.primaryAlbedo, select(0.0, 1.0, res.demodValid)));
}
