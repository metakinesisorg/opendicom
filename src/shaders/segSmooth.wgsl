// GPU Compute 3D Separable Gaussian Smoothing for Smooth Organic SEG Surfaces
// Runs in <0.4 ms directly on the GPU (zero CPU stall when dragging segment opacity sliders).
// Channel R = smooth geometric occupancy (visible ? 1 : 0)
// Channel G = smooth opacity-weighted occupancy (visible ? opacity : 0)

struct SegSmoothUniforms {
  srcDims: vec4<u32>, // xyz = segTex dims, w = axis (0=X, 1=Y, 2=Z)
  dstDims: vec4<u32>, // xyz = smoothTex dims, w = 0
};

@group(0) @binding(0) var<uniform> u: SegSmoothUniforms;
@group(0) @binding(1) var segTex: texture_3d<u32>;
@group(0) @binding(2) var<storage, read> segPalette: array<vec4<f32>>;
@group(0) @binding(3) var dstTex: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(4, 4, 4)
fn rasterizeSeg(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dst = u.dstDims.xyz;
  if (gid.x >= dst.x || gid.y >= dst.y || gid.z >= dst.z) {
    return;
  }

  let src = u.srcDims.xyz;
  let srcMax = vec3<i32>(src) - vec3<i32>(1);
  let stepF = vec3<f32>(src) / max(vec3<f32>(dst), vec3<f32>(1.0));
  let baseF = vec3<f32>(gid) * stepF;

  let subX: i32 = select(1, 2, stepF.x > 1.6);
  let subY: i32 = select(1, 2, stepF.y > 1.6);
  let subZ: i32 = select(1, 2, stepF.z > 1.6);

  var gSum: f32 = 0.0;
  var oSum: f32 = 0.0;
  var count: f32 = 0.0;

  for (var kz: i32 = 0; kz < subZ; kz = kz + 1) {
    let fz = baseF.z + ((f32(kz) + 0.5) / f32(subZ)) * stepF.z;
    let iz = clamp(i32(floor(fz)), 0, srcMax.z);
    for (var ky: i32 = 0; ky < subY; ky = ky + 1) {
      let fy = baseF.y + ((f32(ky) + 0.5) / f32(subY)) * stepF.y;
      let iy = clamp(i32(floor(fy)), 0, srcMax.y);
      for (var kx: i32 = 0; kx < subX; kx = kx + 1) {
        let fx = baseF.x + ((f32(kx) + 0.5) / f32(subX)) * stepF.x;
        let ix = clamp(i32(floor(fx)), 0, srcMax.x);
        let id = textureLoad(segTex, vec3<i32>(ix, iy, iz), 0).r;
        if (id > 0u && id < 64u) {
          let a = segPalette[id].a;
          if (a > 0.005) {
            gSum = gSum + 1.0;
            oSum = oSum + a;
          }
        }
        count = count + 1.0;
      }
    }
  }

  let inv = 1.0 / max(1.0, count);
  textureStore(dstTex, vec3<i32>(gid), vec4<f32>(gSum * inv, oSum * inv, 0.0, 1.0));
}

@group(0) @binding(4) var blurSrcTex: texture_3d<f32>;

@compute @workgroup_size(4, 4, 4)
fn blurAxis(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dst = u.dstDims.xyz;
  if (gid.x >= dst.x || gid.y >= dst.y || gid.z >= dst.z) {
    return;
  }

  let maxC = vec3<i32>(dst) - vec3<i32>(1);
  let c = vec3<i32>(gid);
  var delta = vec3<i32>(1, 0, 0);
  if (u.srcDims.w == 1u) {
    delta = vec3<i32>(0, 1, 0);
  } else if (u.srcDims.w == 2u) {
    delta = vec3<i32>(0, 0, 1);
  }

  let pPrev = clamp(c - delta, vec3<i32>(0), maxC);
  let pNext = clamp(c + delta, vec3<i32>(0), maxC);

  let vPrev = textureLoad(blurSrcTex, pPrev, 0).rg;
  let vMid = textureLoad(blurSrcTex, c, 0).rg;
  let vNext = textureLoad(blurSrcTex, pNext, 0).rg;

  let outRg = 0.25 * vPrev + 0.5 * vMid + 0.25 * vNext;
  textureStore(dstTex, c, vec4<f32>(outRg.x, outRg.y, 0.0, 1.0));
}
