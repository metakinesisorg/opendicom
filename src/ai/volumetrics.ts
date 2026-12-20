/**
 * Clinical Quantitative Organ & Lesion Volumetrics + Axial RECIST 1.1 / RANO Diameters
 *
 * Computes per-segment 3D metrics in a fast typed-array pass:
 *  - Volume (mL / cm^3)
 *  - True Axial RECIST 1.1 Longest Diameter (mm) & Perpendicular Short-Axis Diameter (mm)
 *    with exact 2D caliper endpoints on the maximal axial cross-section slice
 *  - Max 3D Bounding Axis Diameter (mm) & Equivalent Spherical Diameter (mm)
 *  - Mean HU / Intensity (when co-registered with CT/MR, supporting cross-grid volumes)
 *  - Oncology PET Metrics: SUVmax, SUVmean, and TLG (Total Lesion Glycolysis = mL * SUVmean)
 */

import { mat4Multiply } from '../core/math';
import type { Vec3, VolumeData } from '../core/types';

export interface AxialRecistCaliper {
  sliceW: number; // normalized [0..1] Z position of the maximal axial slice
  longMm: number;
  shortMm: number;
  longStartUv: [number, number];
  longEndUv: [number, number];
  shortStartUv: [number, number];
  shortEndUv: [number, number];
}

export interface SegmentVolumetricStats {
  id: number;
  voxelCount: number;
  volumeMl: number;
  maxAxisMm: number;
  equivDiameterMm: number;
  /** True RECIST 1.1 longest axial diameter (mm) on the maximal cross-section slice */
  recistLongMm: number;
  /** Maximal perpendicular short-axis diameter (mm) on the same axial slice */
  recistShortMm: number;
  recistCaliper: AxialRecistCaliper | null;
  meanScalar: number | null;
  suvMax: number | null;
  suvMean: number | null;
  tlg: number | null;
}

const MAX_SEG_ID = 64;
const metricsCache = new WeakMap<
  VolumeData,
  { ctRef: VolumeData | null; petRef: VolumeData | null; map: Map<number, SegmentVolumetricStats> }
>();

function clampIdx(v: number, hi: number): number {
  return v < 0 ? 0 : v > hi ? hi : v;
}

/**
 * Compute exact 2D convex hull (Andrew's monotone chain) in physical mm coordinates
 * so longest axial diameter (RECIST 1.1) and perpendicular short axis run in O(B log B)
 * on boundary pixels only (< 1 ms per lesion).
 */
interface Pt2 {
  xMm: number;
  yMm: number;
  u: number;
  v: number;
}

function convexHull2D(pts: Pt2[]): Pt2[] {
  if (pts.length <= 2) return pts;
  const sorted = pts.slice().sort((a, b) => (a.xMm !== b.xMm ? a.xMm - b.xMm : a.yMm - b.yMm));
  const cross = (o: Pt2, a: Pt2, b: Pt2) =>
    (a.xMm - o.xMm) * (b.yMm - o.yMm) - (a.yMm - o.yMm) * (b.xMm - o.xMm);

  const lower: Pt2[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Pt2[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function computeAxialRecistForSegment(
  segScalars: Float32Array | Int16Array | Uint8Array,
  dims: Vec3,
  spacingMm: Vec3,
  segId: number,
  bestZ: number,
): AxialRecistCaliper | null {
  const [nx, ny, nz] = dims;
  const [sx, sy] = spacingMm;
  if (bestZ < 0 || bestZ >= nz) return null;

  const strideZ = nx * ny;
  const zOff = bestZ * strideZ;
  const boundary: Pt2[] = [];

  for (let y = 0; y < ny; y++) {
    const yOff = zOff + y * nx;
    for (let x = 0; x < nx; x++) {
      if ((segScalars[yOff + x] | 0) !== segId) continue;
      const isEdge =
        x === 0 ||
        x === nx - 1 ||
        y === 0 ||
        y === ny - 1 ||
        (segScalars[yOff + x - 1] | 0) !== segId ||
        (segScalars[yOff + x + 1] | 0) !== segId ||
        (segScalars[yOff + x - nx] | 0) !== segId ||
        (segScalars[yOff + x + nx] | 0) !== segId;
      if (isEdge) {
        boundary.push({
          xMm: (x + 0.5) * sx,
          yMm: (y + 0.5) * sy,
          u: (x + 0.5) / nx,
          v: (y + 0.5) / ny,
        });
      }
    }
  }

  if (boundary.length === 0) return null;
  if (boundary.length === 1) {
    const p = boundary[0];
    const d = Math.max(sx, sy);
    return {
      sliceW: (bestZ + 0.5) / nz,
      longMm: d,
      shortMm: Math.min(sx, sy),
      longStartUv: [p.u, p.v],
      longEndUv: [p.u, p.v],
      shortStartUv: [p.u, p.v],
      shortEndUv: [p.u, p.v],
    };
  }

  const hull = convexHull2D(boundary);
  let bestDistSq = -1;
  let a = hull[0];
  let b = hull[hull.length - 1];

  for (let i = 0; i < hull.length; i++) {
    const pi = hull[i];
    for (let j = i + 1; j < hull.length; j++) {
      const pj = hull[j];
      const dx = pj.xMm - pi.xMm;
      const dy = pj.yMm - pi.yMm;
      const d2 = dx * dx + dy * dy;
      if (d2 > bestDistSq) {
        bestDistSq = d2;
        a = pi;
        b = pj;
      }
    }
  }

  const rawLongMm = Math.sqrt(Math.max(0, bestDistSq));
  // Add one pixel diagonal width so single-voxel boundaries report true physical span
  const longMm = rawLongMm + Math.min(sx, sy);

  // Unit vector along longest axis & perpendicular normal
  const ux = rawLongMm > 1e-4 ? (b.xMm - a.xMm) / rawLongMm : 1;
  const uy = rawLongMm > 1e-4 ? (b.yMm - a.yMm) / rawLongMm : 0;
  const px = -uy;
  const py = ux;

  // Find maximal perpendicular chord across the boundary points
  let minProj = Infinity;
  let maxProj = -Infinity;
  const midX = 0.5 * (a.xMm + b.xMm);
  const midY = 0.5 * (a.yMm + b.yMm);

  for (const pt of hull) {
    const proj = (pt.xMm - midX) * px + (pt.yMm - midY) * py;
    if (proj < minProj) {
      minProj = proj;
    }
    if (proj > maxProj) {
      maxProj = proj;
    }
  }

  const shortMm = Math.max(Math.min(sx, sy), maxProj - minProj + Math.min(sx, sy));

  // Project short-axis endpoints orthogonally through the midpoint for clean radiological calipers
  const shortStartXMm = midX + px * minProj;
  const shortStartYMm = midY + py * minProj;
  const shortEndXMm = midX + px * maxProj;
  const shortEndYMm = midY + py * maxProj;

  return {
    sliceW: (bestZ + 0.5) / nz,
    longMm,
    shortMm,
    longStartUv: [a.u, a.v],
    longEndUv: [b.u, b.v],
    shortStartUv: [
      Math.max(0, Math.min(1, shortStartXMm / (nx * sx))),
      Math.max(0, Math.min(1, shortStartYMm / (ny * sy))),
    ],
    shortEndUv: [
      Math.max(0, Math.min(1, shortEndXMm / (nx * sx))),
      Math.max(0, Math.min(1, shortEndYMm / (ny * sy))),
    ],
  };
}

export function computeSegmentVolumetrics(
  segVol: VolumeData,
  ctVol: VolumeData | null,
  petVol: VolumeData | null,
): Map<number, SegmentVolumetricStats> {
  const cached = metricsCache.get(segVol);
  if (cached && cached.ctRef === ctVol && cached.petRef === petVol) {
    return cached.map;
  }

  const [nx, ny, nz] = segVol.geometry.dimensions;
  const [sx, sy, sz] = segVol.geometry.spacingMm;
  const voxelVolMm3 = sx * sy * sz;
  const segScalars = segVol.scalars;

  const counts = new Uint32Array(MAX_SEG_ID);
  const minX = new Int32Array(MAX_SEG_ID).fill(nx);
  const maxX = new Int32Array(MAX_SEG_ID).fill(-1);
  const minY = new Int32Array(MAX_SEG_ID).fill(ny);
  const maxY = new Int32Array(MAX_SEG_ID).fill(-1);
  const minZ = new Int32Array(MAX_SEG_ID).fill(nz);
  const maxZ = new Int32Array(MAX_SEG_ID).fill(-1);

  // Track maximal axial cross-section slice per segment for RECIST 1.1
  const bestSliceZ = new Int32Array(MAX_SEG_ID).fill(-1);
  const bestSliceCount = new Uint32Array(MAX_SEG_ID);
  const sliceCounts = new Uint32Array(MAX_SEG_ID);

  const scalarSum = new Float64Array(MAX_SEG_ID);
  const ctCount = new Uint32Array(MAX_SEG_ID);
  const suvSum = new Float64Array(MAX_SEG_ID);
  const suvMaxArr = new Float32Array(MAX_SEG_ID).fill(-1);
  const suvCount = new Uint32Array(MAX_SEG_ID);

  const ctSameGrid =
    ctVol !== null &&
    ctVol.geometry.dimensions[0] === nx &&
    ctVol.geometry.dimensions[1] === ny &&
    ctVol.geometry.dimensions[2] === nz;
  const ctScalars = ctVol ? ctVol.scalars : null;
  const [cnx, cny, cnz] = ctVol ? ctVol.geometry.dimensions : [1, 1, 1];
  const ctStrideZ = cnx * cny;
  const segUvwToCtUvw =
    ctVol && !ctSameGrid
      ? mat4Multiply(ctVol.geometry.worldToUvw, segVol.geometry.uvwToWorld)
      : null;

  const petSameGrid =
    petVol !== null &&
    petVol.geometry.dimensions[0] === nx &&
    petVol.geometry.dimensions[1] === ny &&
    petVol.geometry.dimensions[2] === nz;
  const petScalars = petVol ? petVol.scalars : null;
  const [pnx, pny, pnz] = petVol ? petVol.geometry.dimensions : [1, 1, 1];
  const petStrideZ = pnx * pny;
  const segUvwToPetUvw =
    petVol && !petSameGrid
      ? mat4Multiply(petVol.geometry.worldToUvw, segVol.geometry.uvwToWorld)
      : null;

  const invNx = 1 / Math.max(1, nx);
  const invNy = 1 / Math.max(1, ny);
  const invNz = 1 / Math.max(1, nz);

  let idx = 0;
  for (let z = 0; z < nz; z++) {
    const vz = (z + 0.5) * invNz;
    sliceCounts.fill(0);
    for (let y = 0; y < ny; y++) {
      const vy = (y + 0.5) * invNy;
      for (let x = 0; x < nx; x++) {
        const id = segScalars[idx] | 0;
        if (id > 0 && id < MAX_SEG_ID) {
          counts[id] += 1;
          sliceCounts[id] += 1;
          if (x < minX[id]) minX[id] = x;
          if (x > maxX[id]) maxX[id] = x;
          if (y < minY[id]) minY[id] = y;
          if (y > maxY[id]) maxY[id] = y;
          if (z < minZ[id]) minZ[id] = z;
          if (z > maxZ[id]) maxZ[id] = z;

          if (ctScalars) {
            if (ctSameGrid) {
              scalarSum[id] += ctScalars[idx];
              ctCount[id] += 1;
            } else if (segUvwToCtUvw) {
              const vx = (x + 0.5) * invNx;
              const m = segUvwToCtUvw;
              const cu = m[0] * vx + m[4] * vy + m[8] * vz + m[12];
              const cv = m[1] * vx + m[5] * vy + m[9] * vz + m[13];
              const cw = m[2] * vx + m[6] * vy + m[10] * vz + m[14];
              if (cu >= 0 && cu <= 1 && cv >= 0 && cv <= 1 && cw >= 0 && cw <= 1) {
                const cx = clampIdx(Math.floor(cu * cnx), cnx - 1);
                const cy = clampIdx(Math.floor(cv * cny), cny - 1);
                const cz = clampIdx(Math.floor(cw * cnz), cnz - 1);
                scalarSum[id] += ctScalars[cx + cy * cnx + cz * ctStrideZ];
                ctCount[id] += 1;
              }
            }
          }

          if (petScalars) {
            let suv = -1;
            if (petSameGrid) {
              suv = petScalars[idx];
            } else if (segUvwToPetUvw) {
              const vx = (x + 0.5) * invNx;
              const m = segUvwToPetUvw;
              const pu = m[0] * vx + m[4] * vy + m[8] * vz + m[12];
              const pv = m[1] * vx + m[5] * vy + m[9] * vz + m[13];
              const pw = m[2] * vx + m[6] * vy + m[10] * vz + m[14];
              if (pu >= 0 && pu <= 1 && pv >= 0 && pv <= 1 && pw >= 0 && pw <= 1) {
                const px = clampIdx(Math.floor(pu * pnx), pnx - 1);
                const py = clampIdx(Math.floor(pv * pny), pny - 1);
                const pz = clampIdx(Math.floor(pw * pnz), pnz - 1);
                suv = petScalars[px + py * pnx + pz * petStrideZ];
              }
            }
            if (suv >= 0) {
              suvSum[id] += suv;
              suvCount[id] += 1;
              if (suv > suvMaxArr[id]) suvMaxArr[id] = suv;
            }
          }
        }
        idx++;
      }
    }
    for (let id = 1; id < MAX_SEG_ID; id++) {
      if (sliceCounts[id] > bestSliceCount[id]) {
        bestSliceCount[id] = sliceCounts[id];
        bestSliceZ[id] = z;
      }
    }
  }

  const result = new Map<number, SegmentVolumetricStats>();
  for (let id = 1; id < MAX_SEG_ID; id++) {
    const cnt = counts[id];
    if (cnt === 0) continue;

    const volMm3 = cnt * voxelVolMm3;
    const volumeMl = volMm3 * 0.001;
    const dxMm = (maxX[id] - minX[id] + 1) * sx;
    const dyMm = (maxY[id] - minY[id] + 1) * sy;
    const dzMm = (maxZ[id] - minZ[id] + 1) * sz;
    const maxAxisMm = Math.max(dxMm, dyMm, dzMm);
    const equivDiameterMm = 2.0 * Math.cbrt((3.0 * volMm3) / (4.0 * Math.PI));

    const recistCaliper = computeAxialRecistForSegment(
      segScalars,
      [nx, ny, nz],
      [sx, sy, sz],
      id,
      bestSliceZ[id],
    );
    const recistLongMm = recistCaliper ? recistCaliper.longMm : Math.max(dxMm, dyMm);
    const recistShortMm = recistCaliper ? recistCaliper.shortMm : Math.min(dxMm, dyMm);

    const meanScalar = ctCount[id] > 0 ? scalarSum[id] / ctCount[id] : null;
    const hasSuv = suvCount[id] > 0 && suvMaxArr[id] >= 0;
    const suvMax = hasSuv ? suvMaxArr[id] : null;
    const suvMean = hasSuv ? suvSum[id] / suvCount[id] : null;
    const tlg = suvMean !== null ? volumeMl * suvMean : null;

    result.set(id, {
      id,
      voxelCount: cnt,
      volumeMl,
      maxAxisMm,
      equivDiameterMm,
      recistLongMm,
      recistShortMm,
      recistCaliper,
      meanScalar,
      suvMax,
      suvMean,
      tlg,
    });
  }

  metricsCache.set(segVol, { ctRef: ctVol, petRef: petVol, map: result });
  return result;
}

export function formatSegmentMetricsInline(stats: SegmentVolumetricStats): string {
  const volStr =
    stats.volumeMl >= 100
      ? `${Math.round(stats.volumeMl).toLocaleString()} mL`
      : `${stats.volumeMl.toFixed(1)} mL`;
  const recistStr = `${Math.round(stats.recistLongMm)}×${Math.round(stats.recistShortMm)} mm`;
  if (stats.suvMax !== null && stats.suvMax > 0.5) {
    return `${volStr} · ${recistStr} · SUV ${stats.suvMax.toFixed(1)}`;
  }
  return `${volStr} · ${recistStr}`;
}

export function formatSegmentMetricsTooltip(
  name: string,
  stats: SegmentVolumetricStats,
  modality: string,
): string {
  const parts = [
    `${name}`,
    `Volume: ${stats.volumeMl.toFixed(2)} mL`,
    `Axial RECIST: ${stats.recistLongMm.toFixed(1)} × ${stats.recistShortMm.toFixed(1)} mm`,
    `3D Span: ${stats.maxAxisMm.toFixed(1)} mm (Eq. Ø ${stats.equivDiameterMm.toFixed(1)} mm)`,
  ];
  if (stats.meanScalar !== null) {
    const unit = modality === 'CT' ? 'HU' : 'SI';
    parts.push(`Mean: ${Math.round(stats.meanScalar)} ${unit}`);
  }
  if (stats.suvMax !== null && stats.suvMean !== null && stats.tlg !== null) {
    parts.push(
      `SUVmax: ${stats.suvMax.toFixed(2)} · SUVmean: ${stats.suvMean.toFixed(2)} · TLG: ${stats.tlg.toFixed(1)}`,
    );
  }
  return parts.join(' | ');
}
