// Exact 3-Pass Separable 3D Chebyshev (L-infinity) Empty-Space Distance Transform
// Computes exact L-infinity cell distance (capped at 16) from every empty 8^3 sub-macrocell
// (macrocell[idx].x <= 1e-5) to the nearest non-empty sub-macrocell.
// Stores the skip radius directly in macrocell[idx].y for empty cells without modifying
// sigmaMin (macrocell[idx].y) on occupied cells.

struct SkipUniforms {
  subGridDims: vec4<u32>, // xyz = [gx, gy, gz], w = totalSubCells
};

@group(0) @binding(0) var<uniform> params: SkipUniforms;
@group(0) @binding(1) var<storage, read_write> macrocell: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> distA: array<u32>;
@group(0) @binding(3) var<storage, read_write> distB: array<u32>;

const MAX_SKIP: u32 = 16u;

fn cellIdx(x: u32, y: u32, z: u32, gx: u32, gy: u32) -> u32 {
  return x + y * gx + z * gx * gy;
}

@compute @workgroup_size(4, 4, 4)
fn passZ(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gx = params.subGridDims.x;
  let gy = params.subGridDims.y;
  let gz = params.subGridDims.z;
  if (gid.x >= gx || gid.y >= gy || gid.z >= gz) {
    return;
  }

  let baseIdx = cellIdx(gid.x, gid.y, gid.z, gx, gy);
  if (macrocell[baseIdx].x > 1e-5) {
    distA[baseIdx] = 0u;
    return;
  }

  var best: u32 = MAX_SKIP;
  let z0 = i32(gid.z);
  let zMax = i32(gz) - 1;
  for (var dz: i32 = 1; dz <= i32(MAX_SKIP); dz = dz + 1) {
    let zp = z0 + dz;
    if (zp <= zMax) {
      if (macrocell[cellIdx(gid.x, gid.y, u32(zp), gx, gy)].x > 1e-5) {
        best = u32(dz);
        break;
      }
    }
    let zn = z0 - dz;
    if (zn >= 0) {
      if (macrocell[cellIdx(gid.x, gid.y, u32(zn), gx, gy)].x > 1e-5) {
        best = u32(dz);
        break;
      }
    }
  }
  distA[baseIdx] = best;
}

@compute @workgroup_size(4, 4, 4)
fn passY(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gx = params.subGridDims.x;
  let gy = params.subGridDims.y;
  let gz = params.subGridDims.z;
  if (gid.x >= gx || gid.y >= gy || gid.z >= gz) {
    return;
  }

  let baseIdx = cellIdx(gid.x, gid.y, gid.z, gx, gy);
  var best: u32 = distA[baseIdx];
  if (best == 0u) {
    distB[baseIdx] = 0u;
    return;
  }

  let y0 = i32(gid.y);
  let yMax = i32(gy) - 1;
  let strideZ = gx * gy;
  let baseXZ = gid.x + gid.z * strideZ;
  for (var dy: i32 = 1; dy <= i32(MAX_SKIP); dy = dy + 1) {
    let udy = u32(dy);
    if (udy >= best) {
      break;
    }
    let yp = y0 + dy;
    if (yp <= yMax) {
      let cand = max(udy, distA[baseXZ + u32(yp) * gx]);
      if (cand < best) {
        best = cand;
      }
    }
    let yn = y0 - dy;
    if (yn >= 0) {
      let cand = max(udy, distA[baseXZ + u32(yn) * gx]);
      if (cand < best) {
        best = cand;
      }
    }
  }
  distB[baseIdx] = best;
}

@compute @workgroup_size(4, 4, 4)
fn passX(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gx = params.subGridDims.x;
  let gy = params.subGridDims.y;
  let gz = params.subGridDims.z;
  if (gid.x >= gx || gid.y >= gy || gid.z >= gz) {
    return;
  }

  let baseIdx = cellIdx(gid.x, gid.y, gid.z, gx, gy);
  // Preserve sigmaMin on occupied cells
  if (macrocell[baseIdx].x > 1e-5) {
    return;
  }

  var best: u32 = distB[baseIdx];
  let x0 = i32(gid.x);
  let xMax = i32(gx) - 1;
  let rowBase = gid.y * gx + gid.z * gx * gy;
  for (var dx: i32 = 1; dx <= i32(MAX_SKIP); dx = dx + 1) {
    let udx = u32(dx);
    if (udx >= best) {
      break;
    }
    let xp = x0 + dx;
    if (xp <= xMax) {
      let cand = max(udx, distB[rowBase + u32(xp)]);
      if (cand < best) {
        best = cand;
      }
    }
    let xn = x0 - dx;
    if (xn >= 0) {
      let cand = max(udx, distB[rowBase + u32(xn)]);
      if (cand < best) {
        best = cand;
      }
    }
  }
  macrocell[baseIdx].y = f32(best);
}
