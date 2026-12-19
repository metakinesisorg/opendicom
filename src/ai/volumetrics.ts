/**
 * Clinical Quantitative Organ & Lesion Volumetrics
 * Computes exact per-segment 3D metrics in a single fast typed-array pass (<15 ms):
 *  - Volume (mL / cm^3)
 *  - Max 3D Bounding Axis Diameter (mm) & Equivalent Spherical Diameter (mm)
 *  - Mean HU / Intensity (when co-registered with CT/MR)
 *  - Oncology PET Metrics: SUVmax, SUVmean, and TLG (Total Lesion Glycolysis = mL * SUVmean)
 */

import { mat4Multiply } from '../core/math';
import type { VolumeData } from '../core/types';

export interface SegmentVolumetricStats {
  id: number;
  voxelCount: number;
  volumeMl: number;
  maxAxisMm: number;
  equivDiameterMm: number;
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

  const scalarSum = new Float64Array(MAX_SEG_ID);
  const suvSum = new Float64Array(MAX_SEG_ID);
  const suvMaxArr = new Float32Array(MAX_SEG_ID).fill(-1);
  const suvCount = new Uint32Array(MAX_SEG_ID);

  // Fast direct-index path when CT/MR shares identical grid dimensions with SEG (true for all AI SEGs & phantom)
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
  const ctCount = new Uint32Array(MAX_SEG_ID);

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
    for (let y = 0; y < ny; y++) {
      const vy = (y + 0.5) * invNy;
      for (let x = 0; x < nx; x++) {
        const id = segScalars[idx] | 0;
        if (id > 0 && id < MAX_SEG_ID) {
          counts[id] += 1;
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
      : stats.volumeMl >= 10
        ? `${stats.volumeMl.toFixed(1)} mL`
        : `${stats.volumeMl.toFixed(1)} mL`;
  if (stats.suvMax !== null && stats.suvMax > 0.5) {
    return `${volStr} · SUV ${stats.suvMax.toFixed(1)}`;
  }
  return `${volStr} · ${Math.round(stats.maxAxisMm)} mm`;
}

export function formatSegmentMetricsTooltip(
  name: string,
  stats: SegmentVolumetricStats,
  modality: string,
): string {
  const parts = [
    `${name}`,
    `Volume: ${stats.volumeMl >= 10 ? stats.volumeMl.toFixed(1) : stats.volumeMl.toFixed(2)} mL`,
    `Max Axis: ${stats.maxAxisMm.toFixed(1)} mm (Eq. Ø ${stats.equivDiameterMm.toFixed(1)} mm)`,
  ];
  if (stats.meanScalar !== null) {
    parts.push(
      modality === 'CT'
        ? `Mean: ${Math.round(stats.meanScalar)} HU`
        : `Mean Intensity: ${Math.round(stats.meanScalar)}`,
    );
  }
  if (stats.suvMax !== null && stats.suvMean !== null && stats.tlg !== null) {
    parts.push(
      `SUVmax: ${stats.suvMax.toFixed(2)} · SUVmean: ${stats.suvMean.toFixed(2)} · TLG: ${stats.tlg.toFixed(1)}`,
    );
  }
  return parts.join(' | ');
}
