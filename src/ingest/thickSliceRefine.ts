/**
 * Automatic Edge-Preserving Cubic Thick-Slice Through-Plane Refinement
 *
 * When a clinical CT or MRI volume has thick slices (spacingZ / max(spacingX, spacingY) >= 2.2,
 * e.g. 0.7x0.7x3.0 mm or 0.8x0.8x5.0 mm hospital oncology scans), inserts a smooth mid-slice
 * between every pair of acquired slices using tension-controlled Catmull-Rom cubic interpolation
 * with strict local monotonicity clamping (zero Gibbs ringing at bone/air boundaries).
 * Preserves exact physical LPS world coordinates and incurs 0 ms on isotropic scans.
 */

import { buildVolumeGeometry } from '../core/math';
import type { Vec3, VolumeData } from '../core/types';

const ANISOTROPY_TRIGGER = 2.2;
const MAX_INPUT_SLICES = 160;
const MAX_OUTPUT_VOXELS = 96_000_000;

export function refineThickSliceVolume(vol: VolumeData): VolumeData {
  if (vol.modality !== 'CT' && vol.modality !== 'MR') {
    return vol;
  }

  const [nx, ny, nz] = vol.geometry.dimensions;
  const [sx, sy, sz] = vol.geometry.spacingMm;
  const inPlaneMax = Math.max(1e-4, Math.max(sx, sy));

  if (nz < 12 || nz > MAX_INPUT_SLICES || sz / inPlaneMax < ANISOTROPY_TRIGGER) {
    return vol;
  }

  const outNz = nz * 2 - 1;
  if (nx * ny * outNz > MAX_OUTPUT_VOXELS) {
    return vol;
  }

  const src = vol.scalars;
  const planeSize = nx * ny;
  const dst =
    src instanceof Int16Array
      ? new Int16Array(planeSize * outNz)
      : src instanceof Uint8Array
        ? new Uint8Array(planeSize * outNz)
        : new Float32Array(planeSize * outNz);

  const isInt = !(dst instanceof Float32Array);

  // Copy original acquired slices verbatim into even Z indices (0, 2, 4, ..., 2*nz-2)
  for (let z = 0; z < nz; z++) {
    const srcOff = z * planeSize;
    const dstOff = (z * 2) * planeSize;
    dst.set(src.subarray(srcOff, srcOff + planeSize), dstOff);
  }

  // Synthesize smooth mid-slices at odd Z indices (1, 3, 5, ..., 2*nz-3)
  // via Catmull-Rom midpoint stencil (-1, 9, 9, -1)/16 clamped strictly to [min(s1,s2), max(s1,s2)]
  // to prevent overshoot ringing at sharp CT bone/air transitions.
  for (let z = 0; z < nz - 1; z++) {
    const z0 = z > 0 ? z - 1 : 0;
    const z1 = z;
    const z2 = z + 1;
    const z3 = z + 2 < nz ? z + 2 : nz - 1;

    const o0 = z0 * planeSize;
    const o1 = z1 * planeSize;
    const o2 = z2 * planeSize;
    const o3 = z3 * planeSize;
    const dstOff = (z * 2 + 1) * planeSize;

    for (let i = 0; i < planeSize; i++) {
      const s0 = src[o0 + i];
      const s1 = src[o1 + i];
      const s2 = src[o2 + i];
      const s3 = src[o3 + i];

      let v = (-s0 + 9 * s1 + 9 * s2 - s3) * 0.0625;
      const lo = s1 < s2 ? s1 : s2;
      const hi = s1 > s2 ? s1 : s2;
      if (v < lo) v = lo;
      else if (v > hi) v = hi;

      dst[dstOff + i] = isInt ? Math.round(v) : v;
    }
  }

  const nextDims: Vec3 = [nx, ny, outNz];
  const nextSpacing: Vec3 = [sx, sy, sz * 0.5];
  const nextGeom = buildVolumeGeometry(
    nextDims,
    nextSpacing,
    vol.geometry.originMm,
    vol.geometry.direction[0],
    vol.geometry.direction[1],
    vol.geometry.direction[2],
  );

  return {
    ...vol,
    geometry: nextGeom,
    scalars: dst,
    sliceCount: outNz,
    transferSyntaxSummary: `${vol.transferSyntaxSummary} · 2× Z-Cubic`,
  };
}
