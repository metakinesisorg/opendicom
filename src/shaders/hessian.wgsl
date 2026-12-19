// Kinesis DICOM — Layer 3: Pure-WGSL 3D Hessian Differential-Geometry Compute Shader
// Computes per-voxel 8-channel geometric & textural spectrum (<15 ms on Metal-3):
//   featOutA: (normVal, clamp(gradMag * 6.0, 0, 1), meanVal, clamp(stdVal * 5.0, 0, 1))
//   featOutB: (vesselness, sheetness, blobness, radialDepth)
// Pure core f32/u32/i32 WGSL (zero extensions, strict Tint WGSL syntax).

const PI: f32 = 3.14159265359;
const TWO_PI_OVER_3: f32 = 2.09439510239;

struct HessianUniforms {
  volumeDims: vec4<f32>,   // xyz = [nx, ny, nz], w = huShift
  atlasTexDims: vec4<f32>, // xyz = [ax*34, ay*34, az*34], w = 0
  gridDims: vec4<u32>,     // xyz = [gx, gy, gz], w = 0
  featDims: vec4<u32>,     // xyz = [fx, fy, fz], w = rowStrideTexels (multiple of 64 for 256B copy alignment)
  domainParams: vec4<f32>, // x = domainMin, y = domainMax, z = hessianScaleVox (1.5), w = isCT (0|1)
};

@group(0) @binding(0) var<uniform> u: HessianUniforms;
@group(0) @binding(1) var atlasTex: texture_3d<f32>;
@group(0) @binding(2) var pageTableTex: texture_3d<u32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var<storage, read_write> featOutA: array<u32>;
@group(0) @binding(5) var<storage, read_write> featOutB: array<u32>;

// Exact same ghost-bordered 32^3 -> 34^3 bricked volume sampler as pathtrace.wgsl
fn sampleBrickedVolume(uvw: vec3<f32>) -> f32 {
  let clampedUvw = clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0));
  let dims = u.volumeDims.xyz;
  let vox = clamp(clampedUvw * dims, vec3<f32>(0.0), dims - vec3<f32>(1e-4));
  let b = clamp(
    vec3<i32>(floor(vox * (1.0 / 32.0))),
    vec3<i32>(0),
    vec3<i32>(u.gridDims.xyz) - vec3<i32>(1),
  );
  let page = textureLoad(pageTableTex, b, 0);
  if (page.a == 0u) {
    return u.volumeDims.w;
  }
  let localVox = clamp(vox - vec3<f32>(b) * 32.0, vec3<f32>(0.0), vec3<f32>(32.0));
  let atlasVox = vec3<f32>(page.rgb) * 34.0 + localVox + vec3<f32>(1.0);
  let atlasUvw = atlasVox / u.atlasTexDims.xyz;
  return textureSampleLevel(atlasTex, linearSampler, atlasUvw, 0.0).r - u.volumeDims.w;
}

fn sampleNorm(uvw: vec3<f32>) -> f32 {
  let val = sampleBrickedVolume(uvw);
  let span = max(1.0, u.domainParams.y - u.domainParams.x);
  return clamp((val - u.domainParams.x) / span, 0.0, 1.0);
}

// Exact Analytic Cardano Closed-Form Symmetric 3x3 Eigensolver
// Returns eigenvalues (l1, l2, l3) sorted by ascending magnitude |l1| <= |l2| <= |l3|
fn eigenvaluesSym3x3(
  a: f32,
  b: f32,
  c: f32,
  d: f32,
  e: f32,
  f: f32,
) -> vec3<f32> {
  var eig1: f32 = a;
  var eig2: f32 = b;
  var eig3: f32 = c;

  let p1 = d * d + e * e + f * f;
  if (p1 > 1e-12) {
    let q = (a + b + c) * (1.0 / 3.0);
    let da = a - q;
    let db = b - q;
    let dc = c - q;
    let p2 = da * da + db * db + dc * dc + 2.0 * p1;
    let p = sqrt(max(1e-18, p2 * (1.0 / 6.0)));
    let invP = 1.0 / p;

    let b00 = da * invP;
    let b11 = db * invP;
    let b22 = dc * invP;
    let b01 = d * invP;
    let b02 = e * invP;
    let b12 = f * invP;

    let detB = b00 * (b11 * b22 - b12 * b12)
             - b01 * (b01 * b22 - b12 * b02)
             + b02 * (b01 * b12 - b11 * b02);
    let r = clamp(detB * 0.5, -1.0, 1.0);
    let phi = acos(r) * (1.0 / 3.0);

    eig1 = q + 2.0 * p * cos(phi);
    eig3 = q + 2.0 * p * cos(phi + TWO_PI_OVER_3);
    eig2 = 3.0 * q - eig1 - eig3;
  }

  // Sort ascending by |lambda|: |l1| <= |l2| <= |l3|
  var l1 = eig1;
  var l2 = eig2;
  var l3 = eig3;
  if (abs(l1) > abs(l2)) {
    let tmp = l1;
    l1 = l2;
    l2 = tmp;
  }
  if (abs(l2) > abs(l3)) {
    let tmp = l2;
    l2 = l3;
    l3 = tmp;
  }
  if (abs(l1) > abs(l2)) {
    let tmp = l1;
    l1 = l2;
    l2 = tmp;
  }
  return vec3<f32>(l1, l2, l3);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u.featDims.x || gid.y >= u.featDims.y || gid.z >= u.featDims.z) {
    return;
  }

  let fDims = vec3<f32>(u.featDims.xyz);
  let invFeat = vec3<f32>(1.0) / max(vec3<f32>(1.0), fDims);
  let uvw = (vec3<f32>(gid) + vec3<f32>(0.5)) * invFeat;

  // Center normalized intensity
  let c0 = sampleNorm(uvw);

  // Sharp 1-voxel 3D central-difference gradient magnitude
  let gxP = sampleNorm(uvw + vec3<f32>(invFeat.x, 0.0, 0.0));
  let gxM = sampleNorm(uvw - vec3<f32>(invFeat.x, 0.0, 0.0));
  let gyP = sampleNorm(uvw + vec3<f32>(0.0, invFeat.y, 0.0));
  let gyM = sampleNorm(uvw - vec3<f32>(0.0, invFeat.y, 0.0));
  let gzP = sampleNorm(uvw + vec3<f32>(0.0, 0.0, invFeat.z));
  let gzM = sampleNorm(uvw - vec3<f32>(0.0, 0.0, invFeat.z));
  let gradVec = vec3<f32>(gxP - gxM, gyP - gyM, gzP - gzM) * 0.5;
  let gradMag = length(gradVec);

  // 2nd-order central-difference 3x3 symmetric Hessian at scale h = 1.5 voxels
  let h = max(0.5, u.domainParams.z);
  let sx = invFeat.x * h;
  let sy = invFeat.y * h;
  let sz = invFeat.z * h;
  let invH2 = 1.0 / (h * h);

  let dx = vec3<f32>(sx, 0.0, 0.0);
  let dy = vec3<f32>(0.0, sy, 0.0);
  let dz = vec3<f32>(0.0, 0.0, sz);

  let px = sampleNorm(uvw + dx);
  let mx = sampleNorm(uvw - dx);
  let py = sampleNorm(uvw + dy);
  let my = sampleNorm(uvw - dy);
  let pz = sampleNorm(uvw + dz);
  let mz = sampleNorm(uvw - dz);

  let pxpy = sampleNorm(uvw + dx + dy);
  let pxmy = sampleNorm(uvw + dx - dy);
  let mxpy = sampleNorm(uvw - dx + dy);
  let mxmy = sampleNorm(uvw - dx - dy);

  let pxpz = sampleNorm(uvw + dx + dz);
  let pxmz = sampleNorm(uvw + dx - dz);
  let mxpz = sampleNorm(uvw - dx + dz);
  let mxmz = sampleNorm(uvw - dx - dz);

  let pypz = sampleNorm(uvw + dy + dz);
  let pymz = sampleNorm(uvw + dy - dz);
  let mypz = sampleNorm(uvw - dy + dz);
  let mymz = sampleNorm(uvw - dy - dz);

  // Local 19-tap smoothed mean & standard deviation over the 3x3x3 neighborhood
  let sumVal = c0 + px + mx + py + my + pz + mz
             + pxpy + pxmy + mxpy + mxmy
             + pxpz + pxmz + mxpz + mxmz
             + pypz + pymz + mypz + mymz;
  let sumSq = c0 * c0 + px * px + mx * mx + py * py + my * my + pz * pz + mz * mz
            + pxpy * pxpy + pxmy * pxmy + mxpy * mxpy + mxmy * mxmy
            + pxpz * pxpz + pxmz * pxmz + mxpz * mxpz + mxmz * mxmz
            + pypz * pypz + pymz * pymz + mypz * mypz + mymz * mymz;
  let inv19: f32 = 1.0 / 19.0;
  let meanVal = clamp(sumVal * inv19, 0.0, 1.0);
  let variance = max(0.0, sumSq * inv19 - meanVal * meanVal);
  let stdVal = sqrt(variance);

  // Symmetric Hessian components
  let hxx = (px - 2.0 * c0 + mx) * invH2;
  let hyy = (py - 2.0 * c0 + my) * invH2;
  let hzz = (pz - 2.0 * c0 + mz) * invH2;
  let hxy = (pxpy - pxmy - mxpy + mxmy) * (0.25 * invH2);
  let hxz = (pxpz - pxmz - mxpz + mxmz) * (0.25 * invH2);
  let hyz = (pypz - pymz - mypz + mymz) * (0.25 * invH2);

  // Analytic Cardano eigenvalues sorted by |l1| <= |l2| <= |l3|
  let eigs = eigenvaluesSym3x3(hxx, hyy, hzz, hxy, hxz, hyz);
  let l1 = eigs.x;
  let l2 = eigs.y;
  let l3 = eigs.z;

  let a1 = abs(l1);
  let a2 = abs(l2);
  let a3 = abs(l3);
  let s2 = l1 * l1 + l2 * l2 + l3 * l3;

  // Structureness scale tuned for normalized [0, 1] CT/MRI intensities at h = 1.5
  let twoC2: f32 = 0.0128;
  let structFactor = 1.0 - exp(-s2 / twoC2);

  // 1) Frangi Vesselness (bright tubular structures: l2 < 0 && l3 < 0)
  let ra = a2 / max(1e-6, a3);
  let rb = a1 / max(1e-6, sqrt(a2 * a3));
  let vesselTerm = (1.0 - exp(-(ra * ra) * 2.0)) * exp(-(rb * rb) * 2.0) * structFactor;
  let isBrightTube = (l2 < 0.0) && (l3 < 0.0);
  let vesselness = clamp(select(0.0, vesselTerm, isBrightTube), 0.0, 1.0);

  // 2) Sheetness (bright cortical ribbons / dura / membranes: l3 < 0, |l3| >> |l2|, |l1|)
  let sheetTerm = exp(-(ra * ra) / 0.32) * structFactor;
  let isBrightSheet = (l3 < 0.0);
  let sheetness = clamp(select(0.0, sheetTerm, isBrightSheet), 0.0, 1.0);

  // 3) Blobness (bright spherical nodules / lymph nodes / lesions: l1, l2, l3 < 0)
  let blobTerm = (1.0 - exp(-(rb * rb) / 0.35)) * (1.0 - exp(-(ra * ra) * 2.0)) * structFactor * 1.22;
  let isBrightBlob = (l1 < 0.0) && (l2 < 0.0) && (l3 < 0.0);
  let blobness = clamp(select(0.0, blobTerm, isBrightBlob), 0.0, 1.0);

  // 4) Radial Anatomical Depth (0 at outer bounding ellipsoid surface, 1 at deep core)
  let centered = (uvw - vec3<f32>(0.5)) * 2.0;
  let radialDepth = clamp(1.0 - length(centered), 0.0, 1.0);

  let rowStride = u.featDims.w;
  let idx = gid.x + gid.y * rowStride + gid.z * rowStride * u.featDims.y;

  featOutA[idx] = pack4x8unorm(vec4<f32>(
    c0,
    clamp(gradMag * 6.0, 0.0, 1.0),
    meanVal,
    clamp(stdVal * 5.0, 0.0, 1.0),
  ));
  featOutB[idx] = pack4x8unorm(vec4<f32>(
    vesselness,
    sheetness,
    blobness,
    radialDepth,
  ));
}
