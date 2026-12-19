import type { Mat4, Vec3 } from './types';

export function vec3Add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vec3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vec3Scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vec3Dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vec3Len(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vec3Normalize(a: Vec3): Vec3 {
  const len = vec3Len(a);
  if (len < 1e-12) return [0, 0, 1];
  return [a[0] / len, a[1] / len, a[2] / len];
}

export function mat4Identity(): Mat4 {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

/** Column-major mat4 multiply: out = a * b */
export function mat4Multiply(a: Mat4, b: Mat4): Mat4 {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4 + 0];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b0 +
        a[1 * 4 + row] * b1 +
        a[2 * 4 + row] * b2 +
        a[3 * 4 + row] * b3;
    }
  }
  return out;
}

/** Column-major 4x4 matrix inversion (Gauss-Jordan / cofactor expansion) */
export function mat4Invert(m: Mat4): Mat4 {
  const out = new Float32Array(16);
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) {
    return mat4Identity();
  }
  det = 1.0 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

export function mat4TransformPoint(m: Mat4, p: Vec3): Vec3 {
  const x = p[0], y = p[1], z = p[2];
  const w = m[3] * x + m[7] * y + m[11] * z + m[15] || 1;
  return [
    (m[0] * x + m[4] * y + m[8] * z + m[12]) / w,
    (m[1] * x + m[5] * y + m[9] * z + m[13]) / w,
    (m[2] * x + m[6] * y + m[10] * z + m[14]) / w,
  ];
}

export function mat4LookAt(eye: Vec3, target: Vec3, up: Vec3): Mat4 {
  const zAxis = vec3Normalize(vec3Sub(eye, target));
  const xAxis = vec3Normalize(vec3Cross(up, zAxis));
  const yAxis = vec3Cross(zAxis, xAxis);

  const out = new Float32Array(16);
  out[0] = xAxis[0]; out[4] = xAxis[1]; out[8] = xAxis[2]; out[12] = -vec3Dot(xAxis, eye);
  out[1] = yAxis[0]; out[5] = yAxis[1]; out[9] = yAxis[2]; out[13] = -vec3Dot(yAxis, eye);
  out[2] = zAxis[0]; out[6] = zAxis[1]; out[10] = zAxis[2]; out[14] = -vec3Dot(zAxis, eye);
  out[3] = 0;        out[7] = 0;        out[11] = 0;        out[15] = 1;
  return out;
}

/** WebGPU perspective matrix (Z mapped to [0, 1]) */
export function mat4PerspectiveZO(fovYRad: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
  return out;
}

/** Convert IEEE 754 float32 to float16 bit pattern (Uint16) for WebGPU r16float textures */
const _f32Buf = new Float32Array(1);
const _u32Buf = new Uint32Array(_f32Buf.buffer);

export function float32ToFloat16(val: number): number {
  _f32Buf[0] = val;
  const x = _u32Buf[0];
  const sign = (x >> 16) & 0x8000;
  let exp = ((x >> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >> (1 - exp);
    return sign | ((mant + 0x00001000) >> 13);
  } else if (exp >= 31) {
    if (exp === 143 && mant !== 0) return sign | 0x7e00; // NaN
    return sign | 0x7c00; // Inf
  }
  return sign | (exp << 10) | ((mant + 0x00001000) >> 13);
}

export function buildVolumeGeometry(
  dimensions: Vec3,
  spacingMm: Vec3,
  originMm: Vec3,
  rowDir: Vec3,
  colDir: Vec3,
  sliceDir: Vec3,
): {
  dimensions: Vec3;
  spacingMm: Vec3;
  originMm: Vec3;
  direction: [Vec3, Vec3, Vec3];
  ijkToWorld: Mat4;
  worldToUvw: Mat4;
  uvwToWorld: Mat4;
  boundsMinMm: Vec3;
  boundsMaxMm: Vec3;
  centerMm: Vec3;
  radiusMm: number;
} {
  const rx = vec3Normalize(rowDir);
  const ry = vec3Normalize(colDir);
  const rz = vec3Normalize(sliceDir);

  const ijkToWorld = new Float32Array(16);
  ijkToWorld[0] = rx[0] * spacingMm[0];
  ijkToWorld[1] = rx[1] * spacingMm[0];
  ijkToWorld[2] = rx[2] * spacingMm[0];
  ijkToWorld[3] = 0;

  ijkToWorld[4] = ry[0] * spacingMm[1];
  ijkToWorld[5] = ry[1] * spacingMm[1];
  ijkToWorld[6] = ry[2] * spacingMm[1];
  ijkToWorld[7] = 0;

  ijkToWorld[8] = rz[0] * spacingMm[2];
  ijkToWorld[9] = rz[1] * spacingMm[2];
  ijkToWorld[10] = rz[2] * spacingMm[2];
  ijkToWorld[11] = 0;

  ijkToWorld[12] = originMm[0];
  ijkToWorld[13] = originMm[1];
  ijkToWorld[14] = originMm[2];
  ijkToWorld[15] = 1;

  // UVW [0,1]^3 -> IJK [0, dims] -> World (mm)
  const uvwToIjk = new Float32Array(16);
  uvwToIjk[0] = dimensions[0];
  uvwToIjk[5] = dimensions[1];
  uvwToIjk[10] = dimensions[2];
  uvwToIjk[12] = -0.5;
  uvwToIjk[13] = -0.5;
  uvwToIjk[14] = -0.5;
  uvwToIjk[15] = 1;

  const uvwToWorld = mat4Multiply(ijkToWorld, uvwToIjk);
  const worldToUvw = mat4Invert(uvwToWorld);

  // Compute physical AABB from all 8 corners of UVW [0, 1]^3
  const boundsMinMm: Vec3 = [Infinity, Infinity, Infinity];
  const boundsMaxMm: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let ix = 0; ix <= 1; ix++) {
    for (let iy = 0; iy <= 1; iy++) {
      for (let iz = 0; iz <= 1; iz++) {
        const p = mat4TransformPoint(uvwToWorld, [ix, iy, iz]);
        for (let k = 0; k < 3; k++) {
          if (p[k] < boundsMinMm[k]) boundsMinMm[k] = p[k];
          if (p[k] > boundsMaxMm[k]) boundsMaxMm[k] = p[k];
        }
      }
    }
  }

  const centerMm: Vec3 = [
    (boundsMinMm[0] + boundsMaxMm[0]) * 0.5,
    (boundsMinMm[1] + boundsMaxMm[1]) * 0.5,
    (boundsMinMm[2] + boundsMaxMm[2]) * 0.5,
  ];
  const halfDiag = vec3Sub(boundsMaxMm, centerMm);
  const radiusMm = vec3Len(halfDiag);

  return {
    dimensions,
    spacingMm,
    originMm,
    direction: [rx, ry, rz],
    ijkToWorld,
    worldToUvw,
    uvwToWorld,
    boundsMinMm,
    boundsMaxMm,
    centerMm,
    radiusMm,
  };
}
