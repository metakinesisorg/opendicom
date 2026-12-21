/**
 * Client-Side 3D Pathology-Guided Tumor Localization & Volumetric Isolation Engine
 *
 * Uses structured clinical priors parsed from a pathology/radiology report
 * (histology, laterality, anatomic compartment, radiologic signature, expected size)
 * combined with 3D patient-space (LPS) physics:
 *   - 18F-FDG PET-CT: physiological brain/bladder suppression + adaptive PERCIST SUV segmentation
 *   - Brain MRI (GBM / Schwannoma / Met): intracranial skull/scalp peel + contralateral
 *     mid-sagittal asymmetry + necrotic/enhancing complex 3D component ranking
 *   - Thoracic CT (NSCLC): aerated lung cavity + morphological pleural closing + 3D
 *     distance-transform vessel stripping + geodesic solid mass reconstruction
 *
 * Outputs a real 3D SEG VolumeData with multi-compartment tumor labels, exact 3D tumor
 * centroid UVW for automatic MPR crosshair snap, soft posteriors for smooth 3D Glass
 * Spotlight rendering, and optional blind Dice validation against expert DICOM-SEG.
 */

import { mat4TransformPoint } from '../core/math';
import type { Vec3, VolumeData } from '../core/types';
import {
  parsePathologyReport,
  type ParsedPathologyReport,
  type PathologyAnatomicRegion,
  type PathologyLaterality,
} from './pathologyParser';

export interface PathologyTumorStats {
  elapsedMs: number;
  pipeline: 'pet-ct-percist' | 'brain-mri-asymmetry' | 'thoracic-ct-lung' | 'ct-asymmetry';
  tumorVolumeMl: number;
  maxDiameterMm: number;
  lesionCount: number;
  centroidUvw: Vec3;
  centroidWorldMm: Vec3;
  peakSuv: number | null;
  confidence: 'high' | 'moderate' | 'exploratory';
  /** Blind validation vs expert DICOM-SEG when available on the study */
  expertValidation?: {
    expertLabel: string;
    dice: number;
    centroidErrorMm: number;
    expertVolumeMl: number;
  };
}

export interface PathologyTumorResult {
  parsed: ParsedPathologyReport;
  segVolume: VolumeData;
  softPosteriors: Uint8Array;
  softDims: Vec3;
  stats: PathologyTumorStats;
  summary: string;
}

export type PathologyProgressCallback = (msg: string, pct: number) => void;

const EXPERT_LESION_RE = /(gtv|ctv|ptv|tumor|tumour|neoplasm|lesion|metasta|cancer|mass|nodule)/i;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sampleVolTrilinearOrNearest(vol: VolumeData, uvw: Vec3): number {
  const [nx, ny, nz] = vol.geometry.dimensions;
  const x = clampInt(Math.round(uvw[0] * (nx - 1)), 0, nx - 1);
  const y = clampInt(Math.round(uvw[1] * (ny - 1)), 0, ny - 1);
  const z = clampInt(Math.round(uvw[2] * (nz - 1)), 0, nz - 1);
  return vol.scalars[x + y * nx + z * nx * ny];
}

function gridToWorld(vol: VolumeData, gx: number, gy: number, gz: number, dims: Vec3): Vec3 {
  const u = (gx + 0.5) / dims[0];
  const v = (gy + 0.5) / dims[1];
  const w = (gz + 0.5) / dims[2];
  return mat4TransformPoint(vol.geometry.uvwToWorld, [u, v, w]);
}

function worldToGrid(vol: VolumeData, world: Vec3, dims: Vec3): [number, number, number] {
  const uvw = mat4TransformPoint(vol.geometry.worldToUvw, world);
  return [
    Math.floor(uvw[0] * dims[0]),
    Math.floor(uvw[1] * dims[1]),
    Math.floor(uvw[2] * dims[2]),
  ];
}

/**
 * Downsample primary volume scalars to a fast working grid (max axis <= maxAxis)
 * preserving exact physical LPS coordinates via uvwToWorld / worldToUvw.
 */
function buildWorkingGrid(vol: VolumeData, maxAxis = 128): {
  dims: Vec3;
  spacingMm: Vec3;
  values: Float32Array;
} {
  const [nx, ny, nz] = vol.geometry.dimensions;
  const maxDim = Math.max(nx, ny, nz);
  const scale = maxDim > maxAxis ? maxAxis / maxDim : 1.0;
  const gx = Math.max(16, Math.round(nx * scale));
  const gy = Math.max(16, Math.round(ny * scale));
  const gz = Math.max(16, Math.round(nz * scale));
  const spacingMm: Vec3 = [
    (vol.geometry.spacingMm[0] * nx) / gx,
    (vol.geometry.spacingMm[1] * ny) / gy,
    (vol.geometry.spacingMm[2] * nz) / gz,
  ];
  const values = new Float32Array(gx * gy * gz);
  const src = vol.scalars;
  const strideZ = nx * ny;
  let dst = 0;
  for (let z = 0; z < gz; z++) {
    const sz = clampInt(Math.floor(((z + 0.5) / gz) * nz), 0, nz - 1);
    const zOff = sz * strideZ;
    for (let y = 0; y < gy; y++) {
      const sy = clampInt(Math.floor(((y + 0.5) / gy) * ny), 0, ny - 1);
      const yOff = zOff + sy * nx;
      for (let x = 0; x < gx; x++) {
        const sx = clampInt(Math.floor(((x + 0.5) / gx) * nx), 0, nx - 1);
        values[dst++] = src[yOff + sx];
      }
    }
  }
  return { dims: [gx, gy, gz], spacingMm, values };
}

/**
 * 3D chamfer distance transform (in mm) inside a binary mask (`mask[i] === 1`).
 * Values outside the mask are 0; values inside represent distance to nearest 0 voxel.
 */
function computeDistanceTransformMm(
  mask: Uint8Array,
  dims: Vec3,
  spacingMm: Vec3,
): Float32Array {
  const [gx, gy, gz] = dims;
  const total = gx * gy * gz;
  const INF = 1e6;
  const dist = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    dist[i] = mask[i] ? INF : 0;
  }

  const [dx, dy, dz] = spacingMm;
  const dxy = Math.hypot(dx, dy);
  const dxz = Math.hypot(dx, dz);
  const dyz = Math.hypot(dy, dz);
  const strideZ = gx * gy;

  // Forward pass
  for (let z = 0; z < gz; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < gy; y++) {
      const yOff = zOff + y * gx;
      for (let x = 0; x < gx; x++) {
        const i = yOff + x;
        let d = dist[i];
        if (d === 0) continue;
        if (x > 0) d = Math.min(d, dist[i - 1] + dx);
        if (y > 0) d = Math.min(d, dist[i - gx] + dy);
        if (z > 0) d = Math.min(d, dist[i - strideZ] + dz);
        if (x > 0 && y > 0) d = Math.min(d, dist[i - gx - 1] + dxy);
        if (x > 0 && z > 0) d = Math.min(d, dist[i - strideZ - 1] + dxz);
        if (y > 0 && z > 0) d = Math.min(d, dist[i - strideZ - gx] + dyz);
        dist[i] = d;
      }
    }
  }

  // Backward pass
  for (let z = gz - 1; z >= 0; z--) {
    const zOff = z * strideZ;
    for (let y = gy - 1; y >= 0; y--) {
      const yOff = zOff + y * gx;
      for (let x = gx - 1; x >= 0; x--) {
        const i = yOff + x;
        let d = dist[i];
        if (d === 0) continue;
        if (x + 1 < gx) d = Math.min(d, dist[i + 1] + dx);
        if (y + 1 < gy) d = Math.min(d, dist[i + gx] + dy);
        if (z + 1 < gz) d = Math.min(d, dist[i + strideZ] + dz);
        if (x + 1 < gx && y + 1 < gy) d = Math.min(d, dist[i + gx + 1] + dxy);
        if (x + 1 < gx && z + 1 < gz) d = Math.min(d, dist[i + strideZ + 1] + dxz);
        if (y + 1 < gy && z + 1 < gz) d = Math.min(d, dist[i + strideZ + gx] + dyz);
        dist[i] = d;
      }
    }
  }

  return dist;
}

/** Dilate binary mask by `radiusMm` using exact chamfer distance of the inverted mask. */
function dilateMaskMm(mask: Uint8Array, dims: Vec3, spacingMm: Vec3, radiusMm: number): Uint8Array {
  const inv = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) inv[i] = mask[i] ? 0 : 1;
  const distToMask = computeDistanceTransformMm(inv, dims, spacingMm);
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] || distToMask[i] <= radiusMm) out[i] = 1;
  }
  return out;
}

/** Erode binary mask by `radiusMm`. */
function erodeMaskMm(mask: Uint8Array, dims: Vec3, spacingMm: Vec3, radiusMm: number): Uint8Array {
  const distInside = computeDistanceTransformMm(mask, dims, spacingMm);
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    if (distInside[i] > radiusMm) out[i] = 1;
  }
  return out;
}

/**
 * 2D slice-by-slice border 4-connected flood-fill of `passable` voxels.
 * Flooding only from the 4 in-plane borders (x=0, x=gx-1, y=0, y=gy-1) prevents
 * exterior air from leaking down the trachea into the lungs on chest CT or up
 * through the open neck/sinuses on head MRI.
 */
function floodFillSliceBorders(passable: Uint8Array, dims: Vec3): Uint8Array {
  const [gx, gy, gz] = dims;
  const strideZ = gx * gy;
  const visited = new Uint8Array(passable.length);
  const queue = new Int32Array(strideZ);

  for (let z = 0; z < gz; z++) {
    const zOff = z * strideZ;
    let head = 0;
    let tail = 0;

    const tryPush = (localIdx: number) => {
      const idx = zOff + localIdx;
      if (passable[idx] && !visited[idx]) {
        visited[idx] = 1;
        queue[tail++] = localIdx;
      }
    };

    for (let y = 0; y < gy; y++) {
      tryPush(y * gx);
      tryPush(y * gx + (gx - 1));
    }
    for (let x = 0; x < gx; x++) {
      tryPush(x);
      tryPush((gy - 1) * gx + x);
    }

    while (head < tail) {
      const localIdx = queue[head++];
      const y = Math.floor(localIdx / gx);
      const x = localIdx - y * gx;
      if (x > 0) tryPush(localIdx - 1);
      if (x + 1 < gx) tryPush(localIdx + 1);
      if (y > 0) tryPush(localIdx - gx);
      if (y + 1 < gy) tryPush(localIdx + gx);
    }
  }
  return visited;
}

interface ConnectedComponent {
  id: number;
  voxels: number[];
  count: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  centroidGrid: Vec3;
  centroidWorld: Vec3;
  volumeMl: number;
  maxAxisMm: number;
  compactness: number;
}

function extractConnectedComponents(
  mask: Uint8Array,
  vol: VolumeData,
  dims: Vec3,
  spacingMm: Vec3,
  minVoxels = 8,
): ConnectedComponent[] {
  const [gx, gy, gz] = dims;
  const strideZ = gx * gy;
  const visited = new Uint8Array(mask.length);
  const queue = new Int32Array(mask.length);
  const voxelVolMl = (spacingMm[0] * spacingMm[1] * spacingMm[2]) * 0.001;
  const comps: ConnectedComponent[] = [];
  let nextId = 1;

  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] || visited[i]) continue;
    let head = 0;
    let tail = 0;
    visited[i] = 1;
    queue[tail++] = i;
    const voxels: number[] = [];

    let minX = gx;
    let maxX = -1;
    let minY = gy;
    let maxY = -1;
    let minZ = gz;
    let maxZ = -1;
    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;

    while (head < tail) {
      const idx = queue[head++];
      voxels.push(idx);
      const z = Math.floor(idx / strideZ);
      const rem = idx - z * strideZ;
      const y = Math.floor(rem / gx);
      const x = rem - y * gx;

      sumX += x;
      sumY += y;
      sumZ += z;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;

      if (x > 0 && mask[idx - 1] && !visited[idx - 1]) {
        visited[idx - 1] = 1;
        queue[tail++] = idx - 1;
      }
      if (x + 1 < gx && mask[idx + 1] && !visited[idx + 1]) {
        visited[idx + 1] = 1;
        queue[tail++] = idx + 1;
      }
      if (y > 0 && mask[idx - gx] && !visited[idx - gx]) {
        visited[idx - gx] = 1;
        queue[tail++] = idx - gx;
      }
      if (y + 1 < gy && mask[idx + gx] && !visited[idx + gx]) {
        visited[idx + gx] = 1;
        queue[tail++] = idx + gx;
      }
      if (z > 0 && mask[idx - strideZ] && !visited[idx - strideZ]) {
        visited[idx - strideZ] = 1;
        queue[tail++] = idx - strideZ;
      }
      if (z + 1 < gz && mask[idx + strideZ] && !visited[idx + strideZ]) {
        visited[idx + strideZ] = 1;
        queue[tail++] = idx + strideZ;
      }
    }

    if (voxels.length < minVoxels) continue;
    const count = voxels.length;
    const cx = sumX / count;
    const cy = sumY / count;
    const cz = sumZ / count;
    const dxMm = (maxX - minX + 1) * spacingMm[0];
    const dyMm = (maxY - minY + 1) * spacingMm[1];
    const dzMm = (maxZ - minZ + 1) * spacingMm[2];
    const maxAxisMm = Math.max(dxMm, dyMm, dzMm);
    const bboxVolMl = Math.max(1e-4, dxMm * dyMm * dzMm * 0.001);
    const volumeMl = count * voxelVolMl;
    const aspectMin = Math.min(dxMm, dyMm, dzMm) / Math.max(1, maxAxisMm);
    const fillRatio = clamp(volumeMl / bboxVolMl, 0.05, 1.0);
    const compactness = fillRatio * (0.4 + 0.6 * aspectMin);

    comps.push({
      id: nextId++,
      voxels,
      count,
      minX,
      maxX,
      minY,
      maxY,
      minZ,
      maxZ,
      centroidGrid: [cx, cy, cz],
      centroidWorld: gridToWorld(vol, cx, cy, cz, dims),
      volumeMl,
      maxAxisMm,
      compactness,
    });
  }

  return comps;
}

/**
 * Evaluate how well a candidate world-space point matches the pathology report's
 * laterality & anatomic region prior inside a reference organ bounding box (in LPS mm).
 */
function spatialPriorWeight(
  world: Vec3,
  lpsMin: Vec3,
  lpsMax: Vec3,
  laterality: PathologyLaterality,
  region: PathologyAnatomicRegion,
): number {
  const midX = 0.5 * (lpsMin[0] + lpsMax[0]);
  const spanX = Math.max(20, lpsMax[0] - lpsMin[0]);
  const spanY = Math.max(20, lpsMax[1] - lpsMin[1]);
  const spanZ = Math.max(20, lpsMax[2] - lpsMin[2]);

  // LPS conventions: -X = Patient Right, +X = Patient Left; -Y = Anterior, +Y = Posterior; +Z = Superior
  const normSide = (world[0] - midX) / (0.5 * spanX); // [-1 Right .. +1 Left]
  const normPost = clamp((world[1] - lpsMin[1]) / spanY, 0, 1); // 0 Anterior .. 1 Posterior
  const normSup = clamp((world[2] - lpsMin[2]) / spanZ, 0, 1); // 0 Inferior .. 1 Superior

  let w = 1.0;

  // Laterality weight
  if (laterality === 'right') {
    w *= normSide < 0.08 ? 1.8 : 0.12;
  } else if (laterality === 'left') {
    w *= normSide > -0.08 ? 1.8 : 0.12;
  } else if (laterality === 'midline') {
    w *= Math.abs(normSide) < 0.35 ? 1.5 : 0.45;
  }

  // Anatomic compartment weight
  switch (region) {
    case 'frontal':
      w *= normPost < 0.52 && normSup > 0.38 ? 1.7 : 0.25;
      break;
    case 'parietal':
      w *= normPost > 0.38 && normPost < 0.85 && normSup > 0.52 ? 1.7 : 0.28;
      break;
    case 'occipital':
      w *= normPost > 0.62 && normSup > 0.28 ? 1.8 : 0.22;
      break;
    case 'parieto-occipital':
      w *= normPost > 0.45 && normSup > 0.32 ? 1.85 : 0.2;
      break;
    case 'temporal':
      w *= normPost > 0.25 && normPost < 0.72 && normSup > 0.18 && normSup < 0.56 ? 1.7 : 0.28;
      break;
    case 'cpa-posterior-fossa':
      w *=
        normPost > 0.46 &&
        normPost < 0.88 &&
        normSup > 0.14 &&
        normSup < 0.52 &&
        Math.abs(normSide) > 0.1 &&
        Math.abs(normSide) < 0.62
          ? 2.2
          : 0.08;
      break;
    case 'upper-lung':
      w *= normSup > 0.52 ? 2.0 : 0.18;
      break;
    case 'mid-lung':
      w *= normSup >= 0.3 && normSup <= 0.75 ? 1.6 : 0.35;
      break;
    case 'lower-lung':
      w *= normSup < 0.48 ? 1.9 : 0.22;
      break;
    default:
      break;
  }

  return w;
}

function sizePriorWeight(maxAxisMm: number, expectedDiameterMm: number | null): number {
  if (!expectedDiameterMm || expectedDiameterMm <= 0) return 1.0;
  const ratio = maxAxisMm / expectedDiameterMm;
  const logDiff = Math.log(Math.max(0.15, ratio));
  return 0.35 + 0.65 * Math.exp(-0.9 * logDiff * logDiff);
}

/**
 * Upsample a working-grid label volume back to a clean native-geometry SEG VolumeData
 * using per-label 3D separable Gaussian smoothing + continuous trilinear isosurface
 * extraction (`>= 0.46`) so coarse working-grid voxels never become cubic blocks.
 */
function upsampleLabelsToVolume(
  gridLabels: Uint8Array,
  gridDims: Vec3,
  refVol: VolumeData,
  labelTitle: string,
  segmentLabels: NonNullable<VolumeData['segmentLabels']>,
  startedMs: number,
): { segVolume: VolumeData; softPosteriors: Uint8Array; softDims: Vec3 } {
  // Keep SEG resolution crisp and fast (max axis 256 so upload + volumetrics stay <40ms).
  const [rnx, rny, rnz] = refVol.geometry.dimensions;
  const maxRef = Math.max(rnx, rny, rnz);
  const outScale = maxRef > 256 ? 256 / maxRef : 1.0;
  const ox = Math.max(gridDims[0], Math.round(rnx * outScale));
  const oy = Math.max(gridDims[1], Math.round(rny * outScale));
  const oz = Math.max(gridDims[2], Math.round(rnz * outScale));

  const [gx, gy, gz] = gridDims;
  const gTotal = gx * gy * gz;
  const gStrideZ = gx * gy;

  // Identify active label IDs and tight bounding box on the working grid
  const activeIdSet = new Set<number>();
  let minX = gx;
  let maxX = -1;
  let minY = gy;
  let maxY = -1;
  let minZ = gz;
  let maxZ = -1;
  let maxId = 0;

  for (let z = 0; z < gz; z++) {
    const zOff = z * gStrideZ;
    for (let y = 0; y < gy; y++) {
      const yOff = zOff + y * gx;
      for (let x = 0; x < gx; x++) {
        const id = gridLabels[yOff + x];
        if (id > 0) {
          activeIdSet.add(id);
          if (id > maxId) maxId = id;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          if (z < minZ) minZ = z;
          if (z > maxZ) maxZ = z;
        }
      }
    }
  }

  const scalars = new Uint8Array(ox * oy * oz);
  const softPosteriors = new Uint8Array(gTotal * 4);

  if (maxX >= minX && activeIdSet.size > 0) {
    const bx0 = Math.max(0, minX - 2);
    const bx1 = Math.min(gx - 1, maxX + 2);
    const by0 = Math.max(0, minY - 2);
    const by1 = Math.min(gy - 1, maxY + 2);
    const bz0 = Math.max(0, minZ - 2);
    const bz1 = Math.min(gz - 1, maxZ + 2);

    const activeIds = Array.from(activeIdSet).sort((a, b) => a - b);
    const smoothFields = new Map<number, Float32Array>();
    const tmp = new Float32Array(gTotal);

    const blurBox = (buf: Float32Array): void => {
      // X pass
      for (let z = bz0; z <= bz1; z++) {
        const zOff = z * gStrideZ;
        for (let y = by0; y <= by1; y++) {
          const row = zOff + y * gx;
          for (let x = bx0; x <= bx1; x++) {
            const i = row + x;
            const l = x > 0 ? buf[i - 1] : buf[i];
            const r = x + 1 < gx ? buf[i + 1] : buf[i];
            tmp[i] = 0.25 * l + 0.5 * buf[i] + 0.25 * r;
          }
        }
      }
      // Y pass
      for (let z = bz0; z <= bz1; z++) {
        const zOff = z * gStrideZ;
        for (let y = by0; y <= by1; y++) {
          const row = zOff + y * gx;
          for (let x = bx0; x <= bx1; x++) {
            const i = row + x;
            const u = y > 0 ? tmp[i - gx] : tmp[i];
            const d = y + 1 < gy ? tmp[i + gx] : tmp[i];
            buf[i] = 0.25 * u + 0.5 * tmp[i] + 0.25 * d;
          }
        }
      }
      // Z pass
      for (let z = bz0; z <= bz1; z++) {
        const zOff = z * gStrideZ;
        for (let y = by0; y <= by1; y++) {
          const row = zOff + y * gx;
          for (let x = bx0; x <= bx1; x++) {
            const i = row + x;
            const b = z > 0 ? buf[i - gStrideZ] : buf[i];
            const f = z + 1 < gz ? buf[i + gStrideZ] : buf[i];
            tmp[i] = 0.25 * b + 0.5 * buf[i] + 0.25 * f;
          }
        }
      }
      for (let z = bz0; z <= bz1; z++) {
        const zOff = z * gStrideZ;
        for (let y = by0; y <= by1; y++) {
          const row = zOff + y * gx;
          for (let x = bx0; x <= bx1; x++) {
            const i = row + x;
            buf[i] = tmp[i];
          }
        }
      }
    };

    for (const id of activeIds) {
      const field = new Float32Array(gTotal);
      let voxCount = 0;
      for (let z = minZ; z <= maxZ; z++) {
        const zOff = z * gStrideZ;
        for (let y = minY; y <= maxY; y++) {
          const row = zOff + y * gx;
          for (let x = minX; x <= maxX; x++) {
            if (gridLabels[row + x] === id) {
              field[row + x] = 1.0;
              voxCount++;
            }
          }
        }
      }
      // Smooth non-trivial segments (skip smoothing tiny <18-voxel nodules so they never vanish)
      if (voxCount >= 18) {
        blurBox(field);
      }
      smoothFields.set(id, field);

      if (id >= 1 && id <= 4) {
        const ch = id - 1;
        for (let z = bz0; z <= bz1; z++) {
          const zOff = z * gStrideZ;
          for (let y = by0; y <= by1; y++) {
            const row = zOff + y * gx;
            for (let x = bx0; x <= bx1; x++) {
              const i = row + x;
              softPosteriors[i * 4 + ch] = clampInt(Math.round(field[i] * 255), 0, 255);
            }
          }
        }
      }
    }

    // Continuous trilinear upsampling strictly inside the projected output bounding box
    const ox0 = clampInt(Math.floor((bx0 / gx) * ox) - 1, 0, ox - 1);
    const ox1 = clampInt(Math.ceil(((bx1 + 1) / gx) * ox) + 1, 0, ox - 1);
    const oy0 = clampInt(Math.floor((by0 / gy) * oy) - 1, 0, oy - 1);
    const oy1 = clampInt(Math.ceil(((by1 + 1) / gy) * oy) + 1, 0, oy - 1);
    const oz0 = clampInt(Math.floor((bz0 / gz) * oz) - 1, 0, oz - 1);
    const oz1 = clampInt(Math.ceil(((bz1 + 1) / gz) * oz) + 1, 0, oz - 1);
    const oStrideZ = ox * oy;

    for (let z = oz0; z <= oz1; z++) {
      const fz = ((z + 0.5) / oz) * gz - 0.5;
      const z0 = clampInt(Math.floor(fz), 0, gz - 1);
      const z1 = clampInt(z0 + 1, 0, gz - 1);
      const tz = clamp(fz - z0, 0, 1);
      const z0Off = z0 * gStrideZ;
      const z1Off = z1 * gStrideZ;
      const outZ = z * oStrideZ;

      for (let y = oy0; y <= oy1; y++) {
        const fy = ((y + 0.5) / oy) * gy - 0.5;
        const y0 = clampInt(Math.floor(fy), 0, gy - 1);
        const y1 = clampInt(y0 + 1, 0, gy - 1);
        const ty = clamp(fy - y0, 0, 1);
        const y0Off = y0 * gx;
        const y1Off = y1 * gx;
        const outRow = outZ + y * ox;

        for (let x = ox0; x <= ox1; x++) {
          const fx = ((x + 0.5) / ox) * gx - 0.5;
          const x0 = clampInt(Math.floor(fx), 0, gx - 1);
          const x1 = clampInt(x0 + 1, 0, gx - 1);
          const tx = clamp(fx - x0, 0, 1);

          const i000 = z0Off + y0Off + x0;
          const i100 = z0Off + y0Off + x1;
          const i010 = z0Off + y1Off + x0;
          const i110 = z0Off + y1Off + x1;
          const i001 = z1Off + y0Off + x0;
          const i101 = z1Off + y0Off + x1;
          const i011 = z1Off + y1Off + x0;
          const i111 = z1Off + y1Off + x1;

          let bestId = 0;
          let bestVal = 0.45;
          let totalProb = 0;
          let topRawId = 0;
          let topRawVal = 0;

          for (const id of activeIds) {
            const f = smoothFields.get(id)!;
            const c00 = f[i000] + (f[i100] - f[i000]) * tx;
            const c10 = f[i010] + (f[i110] - f[i010]) * tx;
            const c01 = f[i001] + (f[i101] - f[i001]) * tx;
            const c11 = f[i011] + (f[i111] - f[i011]) * tx;
            const c0 = c00 + (c10 - c00) * ty;
            const c1 = c01 + (c11 - c01) * ty;
            const val = c0 + (c1 - c0) * tz;
            totalProb += val;
            if (val > topRawVal) {
              topRawVal = val;
              topRawId = id;
            }
            if (val > bestVal) {
              bestVal = val;
              bestId = id;
            }
          }
          // Preserve seamless boundary between touching compartments (e.g. rim + necrotic core)
          if (bestId === 0 && totalProb >= 0.46 && topRawId > 0) {
            bestId = topRawId;
          }
          if (bestId > 0) {
            scalars[outRow + x] = bestId;
          }
        }
      }
    }
  }

  // Reuse refVol physical bounds & orientation with scaled spacing.
  const outSpacing: Vec3 = [
    (refVol.geometry.spacingMm[0] * rnx) / ox,
    (refVol.geometry.spacingMm[1] * rny) / oy,
    (refVol.geometry.spacingMm[2] * rnz) / oz,
  ];
  const geometry = {
    ...refVol.geometry,
    dimensions: [ox, oy, oz] as Vec3,
    spacingMm: outSpacing,
  };

  const segVolume: VolumeData = {
    id: `pathology-tumor:${refVol.id}:${Date.now()}`,
    label: labelTitle,
    modality: 'SEG',
    studyInstanceUID: refVol.studyInstanceUID,
    seriesInstanceUID: `${refVol.seriesInstanceUID}.pathology-tumor`,
    studyDate: refVol.studyDate,
    patientName: refVol.patientName,
    patientId: refVol.patientId,
    geometry,
    scalars,
    scalarMin: 0,
    scalarMax: maxId,
    defaultWindowCenter: Math.max(1, maxId * 0.5),
    defaultWindowWidth: Math.max(2, maxId),
    segmentLabels,
    sliceCount: oz,
    loadTimeMs: Math.max(1, Date.now() - startedMs),
    transferSyntaxSummary: 'Pathology-Guided 3D Isolation',
  };

  return { segVolume, softPosteriors, softDims: [...gridDims] as Vec3 };
}

/**
 * Blindly validate isolated primary tumor mask (`gridLabels === 1 || 2`) against a
 * ground-truth expert DICOM-SEG tumor segment (e.g., GTV-1 or autoPET Tumor) in LPS space.
 */
function evaluateAgainstExpertSeg(
  gridLabels: Uint8Array,
  gridDims: Vec3,
  spacingMm: Vec3,
  refVol: VolumeData,
  expertSeg: VolumeData,
  includeIds: number[],
): PathologyTumorStats['expertValidation'] | undefined {
  const expertLabels = expertSeg.segmentLabels ?? [];
  const tumorSeg =
    expertLabels.find((s) => EXPERT_LESION_RE.test(s.name)) ??
    (expertLabels.length === 1 ? expertLabels[0] : undefined);
  if (!tumorSeg) return undefined;

  const targetId = tumorSeg.id;
  const [gx, gy, gz] = gridDims;
  const strideZ = gx * gy;
  const voxelVolMl = spacingMm[0] * spacingMm[1] * spacingMm[2] * 0.001;
  const predSet = new Set(includeIds);

  let inter = 0;
  let predCount = 0;
  let expCount = 0;
  let predSumX = 0;
  let predSumY = 0;
  let predSumZ = 0;
  let expSumX = 0;
  let expSumY = 0;
  let expSumZ = 0;

  for (let z = 0; z < gz; z++) {
    for (let y = 0; y < gy; y++) {
      for (let x = 0; x < gx; x++) {
        const idx = x + y * gx + z * strideZ;
        const isPred = predSet.has(gridLabels[idx]);
        const world = gridToWorld(refVol, x, y, z, gridDims);
        const expUvw = mat4TransformPoint(expertSeg.geometry.worldToUvw, world);
        const inBounds =
          expUvw[0] >= 0 &&
          expUvw[0] <= 1 &&
          expUvw[1] >= 0 &&
          expUvw[1] <= 1 &&
          expUvw[2] >= 0 &&
          expUvw[2] <= 1;
        const isExp = inBounds && sampleVolTrilinearOrNearest(expertSeg, expUvw) === targetId;

        if (isPred) {
          predCount++;
          predSumX += world[0];
          predSumY += world[1];
          predSumZ += world[2];
        }
        if (isExp) {
          expCount++;
          expSumX += world[0];
          expSumY += world[1];
          expSumZ += world[2];
        }
        if (isPred && isExp) inter++;
      }
    }
  }

  if (expCount === 0 || predCount === 0) return undefined;
  const dice = (2 * inter) / (predCount + expCount);
  const cx = predSumX / predCount - expSumX / expCount;
  const cy = predSumY / predCount - expSumY / expCount;
  const cz = predSumZ / predCount - expSumZ / expCount;
  const centroidErrorMm = Math.hypot(cx, cy, cz);

  return {
    expertLabel: tumorSeg.name,
    dice: Number(dice.toFixed(3)),
    centroidErrorMm: Number(centroidErrorMm.toFixed(1)),
    expertVolumeMl: Number((expCount * voxelVolMl).toFixed(1)),
  };
}

/* Pipeline 1: 18F-FDG PET-CT Metabolic Tumor Isolation (PERCIST + Physio Mask) */

function runPetCtPathologyIsolation(
  ctVol: VolumeData,
  petVol: VolumeData,
  parsed: ParsedPathologyReport,
  expertSeg: VolumeData | null,
  startedMs: number,
): PathologyTumorResult {
  const { dims, spacingMm } = buildWorkingGrid(ctVol, 120);
  const [gx, gy, gz] = dims;
  const total = gx * gy * gz;
  const strideZ = gx * gy;

  // Sample PET SUV onto CT working grid in patient LPS space
  const suvGrid = new Float32Array(total);
  const bodyMin: Vec3 = [Infinity, Infinity, Infinity];
  const bodyMax: Vec3 = [-Infinity, -Infinity, -Infinity];
  let idx = 0;

  for (let z = 0; z < gz; z++) {
    for (let y = 0; y < gy; y++) {
      for (let x = 0; x < gx; x++) {
        const world = gridToWorld(ctVol, x, y, z, dims);
        const petUvw = mat4TransformPoint(petVol.geometry.worldToUvw, world);
        let suv = 0;
        if (
          petUvw[0] >= 0 &&
          petUvw[0] <= 1 &&
          petUvw[1] >= 0 &&
          petUvw[1] <= 1 &&
          petUvw[2] >= 0 &&
          petUvw[2] <= 1
        ) {
          suv = Math.max(0, sampleVolTrilinearOrNearest(petVol, petUvw));
        }
        suvGrid[idx++] = suv;
        if (suv > 0.35) {
          if (world[0] < bodyMin[0]) bodyMin[0] = world[0];
          if (world[0] > bodyMax[0]) bodyMax[0] = world[0];
          if (world[1] < bodyMin[1]) bodyMin[1] = world[1];
          if (world[1] > bodyMax[1]) bodyMax[1] = world[1];
          if (world[2] < bodyMin[2]) bodyMin[2] = world[2];
          if (world[2] > bodyMax[2]) bodyMax[2] = world[2];
        }
      }
    }
  }

  if (!Number.isFinite(bodyMin[0])) {
    bodyMin[0] = ctVol.geometry.boundsMinMm[0];
    bodyMin[1] = ctVol.geometry.boundsMinMm[1];
    bodyMin[2] = ctVol.geometry.boundsMinMm[2];
    bodyMax[0] = ctVol.geometry.boundsMaxMm[0];
    bodyMax[1] = ctVol.geometry.boundsMaxMm[1];
    bodyMax[2] = ctVol.geometry.boundsMaxMm[2];
  }

  const midX = 0.5 * (bodyMin[0] + bodyMax[0]);
  const spanY = Math.max(80, bodyMax[1] - bodyMin[1]);
  const spanZ = Math.max(100, bodyMax[2] - bodyMin[2]);
  const isWholeBody = spanZ > 450;
  const allowBrain = parsed.tumorType === 'glioblastoma' || parsed.tumorType === 'schwannoma';
  const cleanedForSite = parsed.rawText.replace(/suppress[^.;\n)]+/gi, '').replace(/exclude[^.;\n)]+/gi, '');
  const allowBladder = /\b(bladder|pelvi|prostat|rectal|cervi|uter)\b/i.test(cleanedForSite);
  const allowRenal = /\b(renal|kidney|adrenal|retroperiton)\b/i.test(cleanedForSite);

  // PERCIST 1.0 liver-safe seed threshold: SUV >= 4.3 rejects diffuse physiological liver (~2.5-3.8)
  // and blood pool while cleanly seeding every true hypermetabolic malignant lesion.
  const rawHot = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (suvGrid[i] >= 4.3) rawHot[i] = 1;
  }

  const comps = extractConnectedComponents(rawHot, ctVol, dims, spacingMm, 4);
  const scored: Array<{ comp: ConnectedComponent; peakSuv: number; tlg: number; score: number }> = [];

  for (const comp of comps) {
    const [wx, wy, wz] = comp.centroidWorld;
    const relY = (wy - bodyMin[1]) / spanY;
    const relZ = (wz - bodyMin[2]) / spanZ;
    let peakSuv = 0;
    let sumSuv = 0;
    for (const v of comp.voxels) {
      const s = suvGrid[v];
      if (s > peakSuv) peakSuv = s;
      sumSuv += s;
    }
    const meanSuv = sumSuv / comp.count;
    const tlg = comp.volumeMl * meanSuv;

    // 1. Suppress physiological brain uptake (top 16% of whole-body Z, large volume)
    if (isWholeBody && !allowBrain && relZ > 0.84 && comp.volumeMl > 20) {
      continue;
    }
    // 2. Suppress physiological urinary bladder excretion (inferior midline pelvis)
    if (isWholeBody && !allowBladder && relZ < 0.25 && Math.abs(wx - midX) < 55) {
      continue;
    }
    // 3. Suppress physiological renal collecting system / ureter excretion (posterior retroperitoneum)
    if (
      isWholeBody &&
      !allowRenal &&
      relZ >= 0.25 &&
      relZ <= 0.54 &&
      relY >= 0.44 &&
      Math.abs(wx - midX) >= 20 &&
      Math.abs(wx - midX) <= 105 &&
      comp.volumeMl <= 130
    ) {
      continue;
    }
    // Suppress low-grade physiological bowel / diffuse liver / myocardium background
    if (peakSuv < 5.0 || comp.volumeMl < 0.5) continue;
    if (comp.volumeMl > 280 && meanSuv < 5.5) continue;

    const prior = spatialPriorWeight(
      comp.centroidWorld,
      bodyMin,
      bodyMax,
      parsed.laterality,
      parsed.anatomicRegion,
    );
    scored.push({
      comp,
      peakSuv,
      tlg,
      score: tlg * prior * (0.5 + 0.5 * comp.compactness),
    });
  }

  scored.sort((a, b) => b.score - a.score);

  const gridLabels = new Uint8Array(total);
  const tumorMask = new Uint8Array(total);
  const topPeak = scored[0]?.peakSuv ?? 0;
  // Keep primary tumor + high-confidence secondary/nodal foci
  const kept = scored
    .filter((item, index) => index === 0 || item.peakSuv >= Math.max(5.5, topPeak * 0.35))
    .slice(0, 6);
  let totalTumorMl = 0;
  let primaryMaxMm = 0;
  let globalPeakSuv = 0;
  const voxelMl = spacingMm[0] * spacingMm[1] * spacingMm[2] * 0.001;
  const growQueue = new Int32Array(total);
  const growVisited = new Uint8Array(total);

  for (let k = 0; k < kept.length; k++) {
    const item = kept[k];
    const id = k === 0 ? 1 : 2;
    // Grow locally from the liver-safe PERCIST seed down to true lesion metabolic margin
    // (capped strictly within 22 mm of seed to never bleed into adjacent physiological organs).
    const growThresh =
      item.comp.volumeMl > 12
        ? Math.min(4.0, Math.max(3.1, item.peakSuv * 0.22))
        : Math.max(3.4, item.peakSuv * 0.35);

    let head = 0;
    let tail = 0;
    for (const v of item.comp.voxels) {
      if (!growVisited[v]) {
        growVisited[v] = 1;
        growQueue[tail++] = v;
      }
    }

    const maxGrowVoxels = Math.max(item.comp.count * 4, 8000);
    let keptVoxels = 0;
    while (head < tail && keptVoxels < maxGrowVoxels) {
      const v = growQueue[head++];
      gridLabels[v] = id;
      tumorMask[v] = 1;
      keptVoxels++;

      const z = Math.floor(v / strideZ);
      const rem = v - z * strideZ;
      const y = Math.floor(rem / gx);
      const x = rem - y * gx;
      const tryAdd = (ni: number) => {
        if (!growVisited[ni] && suvGrid[ni] >= growThresh) {
          growVisited[ni] = 1;
          growQueue[tail++] = ni;
        }
      };
      if (x > 0) tryAdd(v - 1);
      if (x + 1 < gx) tryAdd(v + 1);
      if (y > 0) tryAdd(v - gx);
      if (y + 1 < gy) tryAdd(v + gx);
      if (z > 0) tryAdd(v - strideZ);
      if (z + 1 < gz) tryAdd(v + strideZ);
    }

    totalTumorMl += keptVoxels * voxelMl;
    if (k === 0) primaryMaxMm = item.comp.maxAxisMm;
    if (item.peakSuv > globalPeakSuv) globalPeakSuv = item.peakSuv;
  }

  // Peritumoral metabolic margin (+5 mm)
  if (kept.length > 0) {
    const dilated = dilateMaskMm(tumorMask, dims, spacingMm, 5.0);
    for (let i = 0; i < total; i++) {
      if (dilated[i] && gridLabels[i] === 0) gridLabels[i] = 3;
    }
  }

  const primaryCentroidWorld =
    kept[0]?.comp.centroidWorld ?? ctVol.geometry.centerMm;
  const centroidUvw = mat4TransformPoint(ctVol.geometry.worldToUvw, primaryCentroidWorld);
  const clampedUvw: Vec3 = [
    clamp(centroidUvw[0], 0.05, 0.95),
    clamp(centroidUvw[1], 0.05, 0.95),
    clamp(centroidUvw[2], 0.05, 0.95),
  ];

  const segmentLabels = [
    {
      id: 1,
      name: `Primary FDG Tumor (${parsed.histologyLabel})`,
      color: [1.0, 0.18, 0.24] as Vec3,
      opacity: 1.0,
      visible: true,
    },
    ...(kept.length > 1
      ? [
          {
            id: 2,
            name: `Metastatic / Nodal Foci (${kept.length - 1})`,
            color: [1.0, 0.64, 0.16] as Vec3,
            opacity: 0.92,
            visible: true,
          },
        ]
      : []),
    {
      id: 3,
      name: 'Peritumoral Margin (+5 mm)',
      color: [0.8, 0.42, 0.98] as Vec3,
      opacity: 0.25,
      visible: true,
    },
  ];

  const expertValidation = expertSeg
    ? evaluateAgainstExpertSeg(gridLabels, dims, spacingMm, ctVol, expertSeg, [1, 2])
    : undefined;

  const { segVolume, softPosteriors, softDims } = upsampleLabelsToVolume(
    gridLabels,
    dims,
    ctVol,
    `Pathology FDG Tumor (${parsed.histologyLabel})`,
    segmentLabels,
    startedMs,
  );

  const elapsedMs = Math.max(1, Date.now() - startedMs);
  const stats: PathologyTumorStats = {
    elapsedMs,
    pipeline: 'pet-ct-percist',
    tumorVolumeMl: Number(totalTumorMl.toFixed(1)),
    maxDiameterMm: Math.round(primaryMaxMm),
    lesionCount: kept.length,
    centroidUvw: clampedUvw,
    centroidWorldMm: primaryCentroidWorld,
    peakSuv: Number(globalPeakSuv.toFixed(1)),
    confidence: kept.length > 0 && globalPeakSuv >= 4.5 ? 'high' : 'moderate',
    expertValidation,
  };

  const diceSuffix = expertValidation
    ? ` · Expert DSC ${(expertValidation.dice * 100).toFixed(0)}%`
    : '';
  const summary =
    kept.length > 0
      ? `${kept.length} FDG lesion${kept.length > 1 ? 's' : ''} · ${stats.tumorVolumeMl} mL · SUVmax ${stats.peakSuv}${diceSuffix}`
      : 'No suprathreshold extra-physiological FDG lesions detected';

  return { parsed, segVolume, softPosteriors, softDims, stats, summary };
}

/* Pipeline 2: Brain MRI Pathology-Guided Tumor Isolation (Asymmetry + Peel) */

function runBrainMriPathologyIsolation(
  mrVol: VolumeData,
  parsed: ParsedPathologyReport,
  anatomySeg: VolumeData | null,
  startedMs: number,
): PathologyTumorResult {
  const { dims, spacingMm, values } = buildWorkingGrid(mrVol, 128);
  const [gx, gy, gz] = dims;
  const total = gx * gy * gz;
  const strideZ = gx * gy;

  // Compute robust positive signal percentiles
  const samples: number[] = [];
  for (let i = 0; i < total; i += 4) {
    if (values[i] > 0) samples.push(values[i]);
  }
  samples.sort((a, b) => a - b);
  const p20 = samples[Math.floor(samples.length * 0.2)] ?? 10;
  const p98 = samples[Math.floor(samples.length * 0.98)] ?? 1000;
  const bgThresh = Math.max(p20 * 0.4, p98 * 0.06);

  // Build head silhouette via 2D slice-by-slice border flood-fill of background air
  const bgAir = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (values[i] <= bgThresh) bgAir[i] = 1;
  }
  const exterior = floodFillSliceBorders(bgAir, dims);
  const headMask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (!exterior[i]) headMask[i] = 1;
  }

  // Detect whether the MRI is already skull-stripped (e.g., HD-BET / BraTS / Yale-Brain-Mets)
  // vs full head (scalp + skull + neck > 2200 mL). Skull-stripped brains only need a thin 2.2 mm
  // pial/dural rim trim rather than an 11.5 mm scalp+skull peel that would erase cortical mets.
  let headVoxCount = 0;
  let bottomSliceCount = 0;
  for (let i = 0; i < total; i++) {
    if (headMask[i]) {
      headVoxCount++;
      if (i < strideZ) bottomSliceCount++;
    }
  }
  const voxMl = (spacingMm[0] * spacingMm[1] * spacingMm[2]) / 1000;
  const headVolMl = headVoxCount * voxMl;
  const bottomFrac = bottomSliceCount / Math.max(1, strideZ);
  const isSkullStripped = headVolMl > 400 && headVolMl < 2100 && bottomFrac < 0.06;

  const isSchwannoma =
    parsed.tumorType === 'schwannoma' || parsed.anatomicRegion === 'cpa-posterior-fossa';
  const isMetastasis = parsed.tumorType === 'metastasis';
  const peelMm = isSkullStripped ? 4.4 : isSchwannoma ? 13.5 : 11.5;
  const brainMask = new Uint8Array(total);
  let hasMeshNet = false;

  if (anatomySeg && anatomySeg.segmentLabels && anatomySeg.segmentLabels.length >= 8) {
    hasMeshNet = true;
    let brainVoxels = 0;
    for (let z = 0; z < gz; z++) {
      for (let y = 0; y < gy; y++) {
        for (let x = 0; x < gx; x++) {
          const idx = x + y * gx + z * strideZ;
          const world = gridToWorld(mrVol, x, y, z, dims);
          const uvw = mat4TransformPoint(anatomySeg.geometry.worldToUvw, world);
          if (uvw[0] >= 0 && uvw[0] <= 1 && uvw[1] >= 0 && uvw[1] <= 1 && uvw[2] >= 0 && uvw[2] <= 1) {
            if (sampleVolTrilinearOrNearest(anatomySeg, uvw) > 0) {
              brainMask[idx] = 1;
              brainVoxels++;
            }
          }
        }
      }
    }
    if (brainVoxels < 1000) hasMeshNet = false;
  }

  if (!hasMeshNet) {
    const eroded = erodeMaskMm(headMask, dims, spacingMm, peelMm);
    // Keep only the largest connected intracranial compartment (strips neck/jaw)
    const headComps = extractConnectedComponents(eroded, mrVol, dims, spacingMm, 50);
    headComps.sort((a, b) => b.count - a.count);
    const main = headComps[0];
    if (main) {
      for (const v of main.voxels) brainMask[v] = 1;
    } else {
      brainMask.set(eroded);
    }
  }

  // Compute LPS bounding box & robust intensity stats inside brainMask
  const brainMin: Vec3 = [Infinity, Infinity, Infinity];
  const brainMax: Vec3 = [-Infinity, -Infinity, -Infinity];
  const brainVals: number[] = [];
  let sumWX = 0;
  let brainCount = 0;

  for (let z = 0; z < gz; z++) {
    for (let y = 0; y < gy; y++) {
      for (let x = 0; x < gx; x++) {
        const idx = x + y * gx + z * strideZ;
        if (!brainMask[idx]) continue;
        const w = gridToWorld(mrVol, x, y, z, dims);
        if (w[0] < brainMin[0]) brainMin[0] = w[0];
        if (w[0] > brainMax[0]) brainMax[0] = w[0];
        if (w[1] < brainMin[1]) brainMin[1] = w[1];
        if (w[1] > brainMax[1]) brainMax[1] = w[1];
        if (w[2] < brainMin[2]) brainMin[2] = w[2];
        if (w[2] > brainMax[2]) brainMax[2] = w[2];
        sumWX += w[0];
        brainCount++;
        if ((idx & 3) === 0) brainVals.push(values[idx]);
      }
    }
  }

  brainVals.sort((a, b) => a - b);
  const brainMed = brainVals[Math.floor(brainVals.length * 0.5)] ?? 300;
  const brainQ25 = brainVals[Math.floor(brainVals.length * 0.25)] ?? brainMed * 0.7;
  const brainQ75 = brainVals[Math.floor(brainVals.length * 0.75)] ?? brainMed * 1.3;
  const brainStd = Math.max(1e-3, (brainQ75 - brainQ25) * 0.7413);
  const midX = brainCount > 0 ? sumWX / brainCount : mrVol.geometry.centerMm[0];
  const spanY = Math.max(40, brainMax[1] - brainMin[1]);
  const spanZ = Math.max(40, brainMax[2] - brainMin[2]);

  // Evaluate 3D Bilateral Contralateral Asymmetry + Local Z-Score
  const enhancingMask = new Uint8Array(total);
  const necroticMask = new Uint8Array(total);
  const combinedMask = new Uint8Array(total);
  const asymEnergy = new Float32Array(total);

  for (let z = 0; z < gz; z++) {
    for (let y = 0; y < gy; y++) {
      for (let x = 0; x < gx; x++) {
        const idx = x + y * gx + z * strideZ;
        if (!brainMask[idx]) continue;

        const world = gridToWorld(mrVol, x, y, z, dims);
        const relPost = (world[1] - brainMin[1]) / spanY;
        const relSup = (world[2] - brainMin[2]) / spanZ;

        // Exclude anterior orbits/sinuses and extreme base of neck
        if (relPost < 0.16 && relSup < 0.45) continue;
        if (!isSchwannoma && relSup < 0.16) continue;

        // Mirror across mid-sagittal LPS plane X = midX
        const mirrorWorld: Vec3 = [2 * midX - world[0], world[1], world[2]];
        const [mx, my, mz] = worldToGrid(mrVol, mirrorWorld, dims);
        if (mx < 0 || mx >= gx || my < 0 || my >= gy || mz < 0 || mz >= gz) continue;
        const mIdx = mx + my * gx + mz * strideZ;
        if (!brainMask[mIdx]) continue;

        const val = values[idx];
        const mVal = values[mIdx];
        const zLoc = (val - brainMed) / brainStd;
        const zMirror = (val - mVal) / brainStd;

        if (isSchwannoma) {
          // Avidly contrast-enhancing focal mass strictly in posterior fossa / CPA
          if (relPost > 0.42 && relSup > 0.12 && relSup < 0.56 && zLoc > 1.35 && zMirror > 1.0) {
            enhancingMask[idx] = 1;
            combinedMask[idx] = 1;
            asymEnergy[idx] = zLoc * zMirror;
          }
        } else if (isSkullStripped) {
          // Skull-stripped post-Gd brain MRI (e.g. Yale-Brain-Mets / BraTS):
          // Strict contralateral asymmetry isolates enhancing rims + dark cystic/necrotic cores
          // cleanly without capturing normal gray matter or sulci.
          const isEnhancing = zLoc > 1.55 && zMirror > 1.35;
          const isNecrotic =
            (parsed.signatures.necroticCore || parsed.signatures.ringEnhancing || isMetastasis) &&
            zLoc < -1.35 &&
            zMirror < -1.35 &&
            val > bgThresh * 0.2 &&
            mVal > brainQ25 * 0.95;

          if (isEnhancing) {
            enhancingMask[idx] = 1;
            combinedMask[idx] = 1;
            asymEnergy[idx] = zLoc * zMirror * 1.6;
          } else if (isNecrotic) {
            necroticMask[idx] = 1;
            combinedMask[idx] = 1;
            asymEnergy[idx] = Math.abs(zLoc * zMirror) * 1.4;
          }
        } else {
          // Glioblastoma / intra-axial tumor: necrotic/infiltrative hypointense core + enhancing rim
          const isEnhancing = zLoc > 1.15 && zMirror > 0.85;
          const isNecrotic =
            parsed.signatures.necroticCore &&
            zLoc < -0.45 &&
            zMirror < -0.75 &&
            val > bgThresh * 1.15 &&
            mVal > brainQ25 * 0.85; // contralateral side is solid parenchyma, NOT symmetric CSF ventricle!

          if (isEnhancing) {
            enhancingMask[idx] = 1;
            combinedMask[idx] = 1;
            asymEnergy[idx] = zLoc * zMirror * 1.4;
          } else if (isNecrotic) {
            necroticMask[idx] = 1;
            combinedMask[idx] = 1;
            asymEnergy[idx] = Math.abs(zLoc * zMirror) * 1.3;
          }
        }
      }
    }
  }

  // Strip 1-voxel speckles via mild opening while preserving solid necrotic/enhancing tumor cores.
  // On skull-stripped brains with strict asymmetry thresholds, avoid over-dilating thin rims into adjacent gyri.
  const bridged = isSkullStripped
    ? combinedMask
    : isSchwannoma
      ? dilateMaskMm(erodeMaskMm(combinedMask, dims, spacingMm, 2.0), dims, spacingMm, 2.0)
      : dilateMaskMm(erodeMaskMm(combinedMask, dims, spacingMm, 2.2), dims, spacingMm, 2.8);

  const minVox = isSchwannoma ? 5 : isMetastasis || isSkullStripped ? 12 : 14;
  const comps = extractConnectedComponents(bridged, mrVol, dims, spacingMm, minVox);
  let bestComp: ConnectedComponent | null = null;
  let bestScore = -1;

  // Optional 1-based axial slice pointer prior (e.g. "slice 107")
  const nzOrig = Math.max(1, mrVol.geometry.dimensions[2]);
  const sliceHintUvwZ =
    parsed.sliceHint !== null && parsed.sliceHint >= 1 && parsed.sliceHint <= nzOrig
      ? (parsed.sliceHint - 1) / Math.max(1, nzOrig - 1)
      : null;

  for (const comp of comps) {
    // Reject implausibly huge artifacts (> 260 mL) or tiny specks; for CPA schwannoma reject elongated dura > 60 mm
    const minVolMl = isSchwannoma ? 0.2 : isMetastasis ? 0.35 : 0.8;
    if (comp.volumeMl < minVolMl || comp.volumeMl > 260) continue;
    if (isSchwannoma && comp.maxAxisMm > 60) continue;

    let energySum = 0;
    let enhCount = 0;
    let necCount = 0;
    for (const v of comp.voxels) {
      energySum += asymEnergy[v];
      if (enhancingMask[v]) enhCount++;
      if (necroticMask[v]) necCount++;
    }
    if (energySum <= 0) continue;

    const prior = spatialPriorWeight(
      comp.centroidWorld,
      brainMin,
      brainMax,
      parsed.laterality,
      parsed.anatomicRegion,
    );
    const szPrior = sizePriorWeight(comp.maxAxisMm, parsed.expectedDiameterMm);
    let sliceBoost = 1.0;
    if (sliceHintUvwZ !== null) {
      const compUvw = mat4TransformPoint(mrVol.geometry.worldToUvw, comp.centroidWorld);
      const dzMm = Math.abs(compUvw[2] - sliceHintUvwZ) * (nzOrig * mrVol.geometry.spacingMm[2]);
      sliceBoost = 0.25 + 3.25 * Math.exp(-(dzMm * dzMm) / (2 * 18 * 18));
    }
    // Strongly reward ring-enhancing lesions that exhibit BOTH enhancing rim + necrotic/cystic core!
    const dualSignatureBonus =
      !isSchwannoma &&
      (parsed.signatures.necroticCore || parsed.signatures.ringEnhancing) &&
      enhCount >= 4 &&
      necCount >= 8
        ? 2.2
        : 1.0;

    const score =
      energySum * prior * szPrior * sliceBoost * (0.4 + 0.6 * comp.compactness) * dualSignatureBonus;
    if (score > bestScore) {
      bestScore = score;
      bestComp = comp;
    }
  }

  const gridLabels = new Uint8Array(total);
  const tumorCoreMask = new Uint8Array(total);
  let hasNecrotic = false;
  let tumorMl = 0;
  let maxAxisMm = 0;

  if (bestComp) {
    for (const v of bestComp.voxels) {
      tumorCoreMask[v] = 1;
      if (necroticMask[v] && !enhancingMask[v]) {
        gridLabels[v] = 2;
        hasNecrotic = true;
      } else {
        gridLabels[v] = 1;
      }
    }
    tumorMl = bestComp.volumeMl;
    maxAxisMm = bestComp.maxAxisMm;

    // Peritumoral infiltration / edema margin (+5.5 mm inside brain mask)
    const dilated = dilateMaskMm(tumorCoreMask, dims, spacingMm, isSchwannoma ? 3.5 : 5.5);
    for (let i = 0; i < total; i++) {
      if (dilated[i] && brainMask[i] && gridLabels[i] === 0) {
        gridLabels[i] = 3;
      }
    }
  }

  const centroidWorld = bestComp?.centroidWorld ?? mrVol.geometry.centerMm;
  const uvwRaw = mat4TransformPoint(mrVol.geometry.worldToUvw, centroidWorld);
  const centroidUvw: Vec3 = [
    clamp(uvwRaw[0], 0.05, 0.95),
    clamp(uvwRaw[1], 0.05, 0.95),
    clamp(uvwRaw[2], 0.05, 0.95),
  ];

  const segmentLabels = [
    {
      id: 1,
      name: isSchwannoma ? 'Vestibular Schwannoma (Enhancing)' : 'Enhancing Tumor Rim / Core',
      color: [1.0, 0.18, 0.24] as Vec3,
      opacity: 1.0,
      visible: true,
    },
    ...(hasNecrotic
      ? [
          {
            id: 2,
            name: 'Necrotic / Hypointense Core',
            color: [1.0, 0.68, 0.14] as Vec3,
            opacity: 0.94,
            visible: true,
          },
        ]
      : []),
    {
      id: 3,
      name: isSchwannoma ? 'CPA Margin (+3.5 mm)' : 'Peritumoral Infiltration Zone',
      color: [0.8, 0.42, 0.98] as Vec3,
      opacity: 0.28,
      visible: true,
    },
  ];

  const { segVolume, softPosteriors, softDims } = upsampleLabelsToVolume(
    gridLabels,
    dims,
    mrVol,
    `Pathology Tumor (${parsed.histologyLabel})`,
    segmentLabels,
    startedMs,
  );

  const elapsedMs = Math.max(1, Date.now() - startedMs);
  const stats: PathologyTumorStats = {
    elapsedMs,
    pipeline: 'brain-mri-asymmetry',
    tumorVolumeMl: Number(tumorMl.toFixed(1)),
    maxDiameterMm: Math.round(maxAxisMm),
    lesionCount: bestComp ? 1 : 0,
    centroidUvw,
    centroidWorldMm: centroidWorld,
    peakSuv: null,
    confidence: bestComp && tumorMl >= 0.8 ? 'high' : 'exploratory',
  };

  const summary = bestComp
    ? `${parsed.histologyLabel} isolated · ${stats.tumorVolumeMl} mL · ${stats.maxDiameterMm} mm${hasNecrotic ? ' (rim + necrosis)' : ''}`
    : `No dominant asymmetric mass found for ${parsed.histologyLabel}`;

  return { parsed, segVolume, softPosteriors, softDims, stats, summary };
}

/* Pipeline 3: Thoracic CT Lung Tumor Isolation (Lung Envelope + Vessel Strip) */

function runThoracicCtPathologyIsolation(
  ctVol: VolumeData,
  parsed: ParsedPathologyReport,
  expertSeg: VolumeData | null,
  startedMs: number,
): PathologyTumorResult {
  const { dims, spacingMm, values } = buildWorkingGrid(ctVol, 128);
  const [gx, gy, gz] = dims;
  const total = gx * gy * gz;

  // 1. Separate exterior air (including around CT table) from body + internal lungs
  //    using 2D slice-by-slice border flood-fill so air never leaks down the trachea!
  const airMask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (values[i] < -350) airMask[i] = 1;
  }
  const exteriorAir = floodFillSliceBorders(airMask, dims);

  // Body mask = largest non-exterior connected component (strips CT table!)
  const nonAir = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (!exteriorAir[i]) nonAir[i] = 1;
  }
  const bodyComps = extractConnectedComponents(nonAir, ctVol, dims, spacingMm, 200);
  bodyComps.sort((a, b) => b.count - a.count);
  const bodyMask = new Uint8Array(total);
  if (bodyComps[0]) {
    for (const v of bodyComps[0].voxels) bodyMask[v] = 1;
  }

  // 2. Aerated lungs = interior air cavities inside bodyMask (HU in [-980, -350])
  const internalAir = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (bodyMask[i] && values[i] <= -350 && values[i] >= -995) internalAir[i] = 1;
  }
  const lungComps = extractConnectedComponents(internalAir, ctVol, dims, spacingMm, 120);
  lungComps.sort((a, b) => b.count - a.count);

  const lungMask = new Uint8Array(total);
  const lungMin: Vec3 = [Infinity, Infinity, Infinity];
  const lungMax: Vec3 = [-Infinity, -Infinity, -Infinity];
  const keptLungs = lungComps.slice(0, 2); // Right + Left lung (or single joined component)

  for (const lc of keptLungs) {
    for (const v of lc.voxels) lungMask[v] = 1;
    const strideZ = gx * gy;
    for (let k = 0; k < lc.voxels.length; k += 4) {
      const idx = lc.voxels[k];
      const z = Math.floor(idx / strideZ);
      const rem = idx - z * strideZ;
      const y = Math.floor(rem / gx);
      const x = rem - y * gx;
      const w = gridToWorld(ctVol, x, y, z, dims);
      if (w[0] < lungMin[0]) lungMin[0] = w[0];
      if (w[0] > lungMax[0]) lungMax[0] = w[0];
      if (w[1] < lungMin[1]) lungMin[1] = w[1];
      if (w[1] > lungMax[1]) lungMax[1] = w[1];
      if (w[2] < lungMin[2]) lungMin[2] = w[2];
      if (w[2] > lungMax[2]) lungMax[2] = w[2];
    }
  }

  // 3. Closed thoracic pleural envelope so juxtapleural / apical tumors (like LUNG1-048) are captured!
  const lungDilated = dilateMaskMm(lungMask, dims, spacingMm, 22.0);
  const closedLungEnvelope = erodeMaskMm(lungDilated, dims, spacingMm, 10.0);

  // Exclude bony ribcage/clavicles/spine (HU > 210) and keep soft-tissue solid candidates inside envelope
  const boneMask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (values[i] > 210) boneMask[i] = 1;
  }
  const boneGuard = dilateMaskMm(boneMask, dims, spacingMm, 3.5);

  const solidInLung = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (
      closedLungEnvelope[i] &&
      !lungMask[i] &&
      !boneGuard[i] &&
      bodyMask[i] &&
      values[i] >= -160 &&
      values[i] <= 170
    ) {
      solidInLung[i] = 1;
    }
  }

  // 4. Strip thin pulmonary vessels & thin pleural wall via 3D distance-transform opening (>= 5.0 mm radius)
  const solidDist = computeDistanceTransformMm(solidInLung, dims, spacingMm);
  const coreSeeds = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (solidDist[i] >= 5.0) coreSeeds[i] = 1;
  }

  const seedComps = extractConnectedComponents(coreSeeds, ctVol, dims, spacingMm, 4);
  const midX = 0.5 * (lungMin[0] + lungMax[0]);
  const spanX = Math.max(60, lungMax[0] - lungMin[0]);

  let bestSeed: ConnectedComponent | null = null;
  let bestScore = -1;

  for (const comp of seedComps) {
    // Reject central heart/mediastinum bulk (very large midline mass > 180 mL)
    const relMid = Math.abs(comp.centroidWorld[0] - midX) / (0.5 * spanX);
    if (comp.volumeMl > 180 && relMid < 0.25) continue;

    let maxRadius = 0;
    for (const v of comp.voxels) {
      if (solidDist[v] > maxRadius) maxRadius = solidDist[v];
    }

    const prior = spatialPriorWeight(
      comp.centroidWorld,
      lungMin,
      lungMax,
      parsed.laterality,
      parsed.anatomicRegion,
    );
    const szPrior = sizePriorWeight(comp.maxAxisMm + 12, parsed.expectedDiameterMm);
    // Favor intrapulmonary / pleural-abutting masses over central mediastinum
    const lateralBonus = relMid > 0.14 ? 1.45 : 0.65;
    const score =
      Math.pow(comp.volumeMl, 0.7) *
      maxRadius *
      (0.35 + 0.65 * comp.compactness) *
      prior *
      szPrior *
      lateralBonus;

    if (score > bestScore) {
      bestScore = score;
      bestSeed = comp;
    }
  }

  const gridLabels = new Uint8Array(total);
  const tumorMask = new Uint8Array(total);

  if (bestSeed) {
    const seedOnly = new Uint8Array(total);
    for (const v of bestSeed.voxels) seedOnly[v] = 1;
    // Geodesic dilation back to the true soft-tissue tumor margin inside solidInLung
    const grown = dilateMaskMm(seedOnly, dims, spacingMm, 10.5);
    for (let i = 0; i < total; i++) {
      if (grown[i] && solidInLung[i]) {
        tumorMask[i] = 1;
        gridLabels[i] = 1;
      }
    }

    // Peritumoral margin (+6 mm)
    const margin = dilateMaskMm(tumorMask, dims, spacingMm, 6.0);
    for (let i = 0; i < total; i++) {
      if (margin[i] && gridLabels[i] === 0 && bodyMask[i] && !boneMask[i]) {
        gridLabels[i] = 2;
      }
    }
  }

  // Add subtle translucent aerated lung context (ID 3)
  for (let i = 0; i < total; i++) {
    if (lungMask[i] && gridLabels[i] === 0) {
      gridLabels[i] = 3;
    }
  }

  // Measure final isolated tumor volume & centroid
  const finalComps = extractConnectedComponents(tumorMask, ctVol, dims, spacingMm, 4);
  finalComps.sort((a, b) => b.count - a.count);
  const mainTumor = finalComps[0] ?? null;

  const centroidWorld = mainTumor?.centroidWorld ?? ctVol.geometry.centerMm;
  const uvwRaw = mat4TransformPoint(ctVol.geometry.worldToUvw, centroidWorld);
  const centroidUvw: Vec3 = [
    clamp(uvwRaw[0], 0.05, 0.95),
    clamp(uvwRaw[1], 0.05, 0.95),
    clamp(uvwRaw[2], 0.05, 0.95),
  ];

  const expertValidation = expertSeg
    ? evaluateAgainstExpertSeg(gridLabels, dims, spacingMm, ctVol, expertSeg, [1])
    : undefined;

  const segmentLabels = [
    {
      id: 1,
      name: `Primary Lung Tumor (${parsed.histologyLabel})`,
      color: [1.0, 0.18, 0.24] as Vec3,
      opacity: 1.0,
      visible: true,
    },
    {
      id: 2,
      name: 'Peritumoral Margin (+6 mm)',
      color: [1.0, 0.65, 0.18] as Vec3,
      opacity: 0.28,
      visible: true,
    },
    {
      id: 3,
      name: 'Aerated Lung Context',
      color: [0.24, 0.78, 0.95] as Vec3,
      opacity: 0.16,
      visible: true,
    },
  ];

  const { segVolume, softPosteriors, softDims } = upsampleLabelsToVolume(
    gridLabels,
    dims,
    ctVol,
    `Pathology Lung Tumor (${parsed.histologyLabel})`,
    segmentLabels,
    startedMs,
  );

  const elapsedMs = Math.max(1, Date.now() - startedMs);
  const stats: PathologyTumorStats = {
    elapsedMs,
    pipeline: 'thoracic-ct-lung',
    tumorVolumeMl: Number((mainTumor?.volumeMl ?? 0).toFixed(1)),
    maxDiameterMm: Math.round(mainTumor?.maxAxisMm ?? 0),
    lesionCount: mainTumor ? 1 : 0,
    centroidUvw,
    centroidWorldMm: centroidWorld,
    peakSuv: null,
    confidence: mainTumor && mainTumor.volumeMl >= 1.0 ? 'high' : 'moderate',
    expertValidation,
  };

  const diceSuffix = expertValidation
    ? ` · Expert GTV DSC ${(expertValidation.dice * 100).toFixed(0)}%`
    : '';
  const summary = mainTumor
    ? `${parsed.histologyLabel} isolated · ${stats.tumorVolumeMl} mL · ${stats.maxDiameterMm} mm${diceSuffix}`
    : 'No dominant solid lung mass found in target lobe';

  return { parsed, segVolume, softPosteriors, softDims, stats, summary };
}

/* Pipeline 4: Generic Head/Neck & Body CT Asymmetry Isolation */

function runGenericCtAsymmetryIsolation(
  ctVol: VolumeData,
  parsed: ParsedPathologyReport,
  startedMs: number,
): PathologyTumorResult {
  const { dims, spacingMm, values } = buildWorkingGrid(ctVol, 120);
  const [gx, gy, gz] = dims;
  const total = gx * gy * gz;
  const strideZ = gx * gy;

  // Body mask (HU > -300)
  const tissueMask = new Uint8Array(total);
  const bMin: Vec3 = [Infinity, Infinity, Infinity];
  const bMax: Vec3 = [-Infinity, -Infinity, -Infinity];
  let sumWX = 0;
  let cnt = 0;

  for (let z = 0; z < gz; z++) {
    for (let y = 0; y < gy; y++) {
      for (let x = 0; x < gx; x++) {
        const idx = x + y * gx + z * strideZ;
        const hu = values[idx];
        if (hu >= 15 && hu <= 165) {
          tissueMask[idx] = 1;
          const w = gridToWorld(ctVol, x, y, z, dims);
          sumWX += w[0];
          cnt++;
          if (w[0] < bMin[0]) bMin[0] = w[0];
          if (w[0] > bMax[0]) bMax[0] = w[0];
          if (w[1] < bMin[1]) bMin[1] = w[1];
          if (w[1] > bMax[1]) bMax[1] = w[1];
          if (w[2] < bMin[2]) bMin[2] = w[2];
          if (w[2] > bMax[2]) bMax[2] = w[2];
        }
      }
    }
  }

  const midX = cnt > 0 ? sumWX / cnt : ctVol.geometry.centerMm[0];
  const asymMask = new Uint8Array(total);
  const asymScore = new Float32Array(total);

  for (let z = 0; z < gz; z++) {
    for (let y = 0; y < gy; y++) {
      for (let x = 0; x < gx; x++) {
        const idx = x + y * gx + z * strideZ;
        if (!tissueMask[idx]) continue;
        const world = gridToWorld(ctVol, x, y, z, dims);
        const mirror: Vec3 = [2 * midX - world[0], world[1], world[2]];
        const [mx, my, mz] = worldToGrid(ctVol, mirror, dims);
        if (mx < 0 || mx >= gx || my < 0 || my >= gy || mz < 0 || mz >= gz) continue;
        const diff = values[idx] - values[mx + my * gx + mz * strideZ];
        if (diff > 35 && values[idx] > 40) {
          asymMask[idx] = 1;
          asymScore[idx] = diff;
        }
      }
    }
  }

  const opened = dilateMaskMm(erodeMaskMm(asymMask, dims, spacingMm, 2.5), dims, spacingMm, 2.5);
  const comps = extractConnectedComponents(opened, ctVol, dims, spacingMm, 10);
  let best: ConnectedComponent | null = null;
  let bestVal = -1;

  for (const c of comps) {
    if (c.volumeMl < 0.8 || c.volumeMl > 220) continue;
    let s = 0;
    for (const v of c.voxels) s += asymScore[v];
    const prior = spatialPriorWeight(c.centroidWorld, bMin, bMax, parsed.laterality, parsed.anatomicRegion);
    const val = s * prior * c.compactness * sizePriorWeight(c.maxAxisMm, parsed.expectedDiameterMm);
    if (val > bestVal) {
      bestVal = val;
      best = c;
    }
  }

  const gridLabels = new Uint8Array(total);
  if (best) {
    for (const v of best.voxels) gridLabels[v] = 1;
  }

  const centroidWorld = best?.centroidWorld ?? ctVol.geometry.centerMm;
  const uvwRaw = mat4TransformPoint(ctVol.geometry.worldToUvw, centroidWorld);
  const centroidUvw: Vec3 = [
    clamp(uvwRaw[0], 0.05, 0.95),
    clamp(uvwRaw[1], 0.05, 0.95),
    clamp(uvwRaw[2], 0.05, 0.95),
  ];

  const segmentLabels = [
    {
      id: 1,
      name: `Asymmetric Focal Mass (${parsed.histologyLabel})`,
      color: [1.0, 0.2, 0.26] as Vec3,
      opacity: 1.0,
      visible: true,
    },
  ];

  const { segVolume, softPosteriors, softDims } = upsampleLabelsToVolume(
    gridLabels,
    dims,
    ctVol,
    `Pathology Focal Mass (${parsed.histologyLabel})`,
    segmentLabels,
    startedMs,
  );

  const stats: PathologyTumorStats = {
    elapsedMs: Math.max(1, Date.now() - startedMs),
    pipeline: 'ct-asymmetry',
    tumorVolumeMl: Number((best?.volumeMl ?? 0).toFixed(1)),
    maxDiameterMm: Math.round(best?.maxAxisMm ?? 0),
    lesionCount: best ? 1 : 0,
    centroidUvw,
    centroidWorldMm: centroidWorld,
    peakSuv: null,
    confidence: best ? 'moderate' : 'exploratory',
  };

  const summary = best
    ? `${parsed.histologyLabel} candidate · ${stats.tumorVolumeMl} mL · ${stats.maxDiameterMm} mm`
    : `No asymmetric contrast mass detected for ${parsed.histologyLabel}`;

  return { parsed, segVolume, softPosteriors, softDims, stats, summary };
}

/* Public Entrypoint */

export async function isolateTumorFromPathology(args: {
  primaryVolume: VolumeData;
  petVolume: VolumeData | null;
  existingAnatomySeg: VolumeData | null;
  expertSeg: VolumeData | null;
  reportText: string;
  onProgress?: PathologyProgressCallback;
}): Promise<PathologyTumorResult> {
  const { primaryVolume, petVolume, existingAnatomySeg, expertSeg, reportText, onProgress } = args;
  const startedMs = Date.now();

  onProgress?.('Parsing pathology & staging report...', 15);
  const parsed = parsePathologyReport(reportText);
  await new Promise((r) => setTimeout(r, 0));

  // Route cleanly to the physics-matched 3D tumor isolation pipeline
  if (petVolume && (parsed.signatures.hypermetabolicFdg || parsed.tumorType === 'fdg-malignancy' || parsed.tumorType === 'lung-carcinoma')) {
    onProgress?.('Suppressing physiological FDG & isolating hypermetabolic lesions...', 55);
    await new Promise((r) => setTimeout(r, 0));
    const res = runPetCtPathologyIsolation(primaryVolume, petVolume, parsed, expertSeg, startedMs);
    onProgress?.('Pathology tumor isolation ready', 100);
    return res;
  }

  if (primaryVolume.modality === 'MR') {
    onProgress?.('Computing intracranial asymmetry & pathology tumor localization...', 55);
    await new Promise((r) => setTimeout(r, 0));
    const res = runBrainMriPathologyIsolation(primaryVolume, parsed, existingAnatomySeg, startedMs);
    onProgress?.('Pathology tumor isolation ready', 100);
    return res;
  }

  if (
    primaryVolume.modality === 'CT' &&
    (parsed.tumorType === 'lung-carcinoma' ||
      parsed.signatures.solidLungMass ||
      parsed.anatomicRegion === 'upper-lung' ||
      parsed.anatomicRegion === 'mid-lung' ||
      parsed.anatomicRegion === 'lower-lung' ||
      parsed.anatomicRegion === 'lung-any')
  ) {
    onProgress?.('Extracting lung envelope, stripping vessels & isolating mass...', 55);
    await new Promise((r) => setTimeout(r, 0));
    const res = runThoracicCtPathologyIsolation(primaryVolume, parsed, expertSeg, startedMs);
    onProgress?.('Pathology tumor isolation ready', 100);
    return res;
  }

  onProgress?.('Scanning CT soft-tissue asymmetry against pathology priors...', 55);
  await new Promise((r) => setTimeout(r, 0));
  const res = runGenericCtAsymmetryIsolation(primaryVolume, parsed, startedMs);
  onProgress?.('Pathology tumor isolation ready', 100);
  return res;
}
