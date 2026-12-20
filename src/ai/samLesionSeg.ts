/**
 * Lightweight Local Foundation Tumor Segmenter (SlimSAM-77 Quantized ONNX, 13.15 MB)
 *
 * Uses SlimSAM-77 uniform quantized encoder (8.5 MB) + prompt/mask decoder (4.7 MB)
 * cached locally via the Cache API to segment arbitrary lesions from a single 2D click
 * on any CT, MRI, or PET slice, then propagates the foundation-model contour into 3D
 * with organic smoothing and exact Axial RECIST 1.1 calipers.
 */

import { resolveModelUrl } from '../config';
import type { Vec3, VolumeData } from '../core/types';
import type { SeedLesionResult } from './seedLesionSeg';
import { computeSegmentVolumetrics } from './volumetrics';

const CACHE_NAME = 'kinesis-models-v1';
const ENCODER_FILE = 'slimsam_encoder_q8.onnx';
const DECODER_FILE = 'slimsam_decoder_q8.onnx';
const SAM_INPUT_SIZE = 1024;
const SAM_MASK_SIZE = 256;
const IMAGENET_MEAN: [number, number, number] = [123.675, 116.28, 103.53];
const IMAGENET_STD: [number, number, number] = [58.395, 57.12, 57.375];

type OrtModule = typeof import('onnxruntime-web/webgpu');
type OrtSession = import('onnxruntime-web/webgpu').InferenceSession;
type OrtTensor = import('onnxruntime-web/webgpu').Tensor;

interface CachedSliceEmbedding {
  key: string;
  imageEmbeddings: OrtTensor;
  imagePositionalEmbeddings: OrtTensor;
}

let ortRef: OrtModule | null = null;
let encoderSession: OrtSession | null = null;
let decoderSession: OrtSession | null = null;
let cachedEmbedding: CachedSliceEmbedding | null = null;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

async function fetchCachedModelBytes(
  fileName: string,
  onProgress?: (msg: string, pct: number) => void,
  label = fileName,
): Promise<Uint8Array> {
  const url = resolveModelUrl(fileName);

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        onProgress?.(`Loading cached ${label}...`, 22);
        return new Uint8Array(await hit.arrayBuffer());
      }
    } catch {
      // Cache API unavailable in restricted contexts; fall through to fetch
    }
  }

  onProgress?.(`Downloading ${label}...`, 15);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(
      `SlimSAM weight ${fileName} not found (HTTP ${resp.status}). Run "pnpm run fetch-assets" or serve public/models/${fileName}.`,
    );
  }
  const buf = await resp.arrayBuffer();

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        url,
        new Response(buf.slice(0), {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );
    } catch {
      // Ignore storage quota errors
    }
  }
  return new Uint8Array(buf);
}

async function ensureSamSessions(
  onProgress?: (msg: string, pct: number) => void,
): Promise<{ ort: OrtModule; encoder: OrtSession; decoder: OrtSession }> {
  if (ortRef && encoderSession && decoderSession) {
    return { ort: ortRef, encoder: encoderSession, decoder: decoderSession };
  }

  onProgress?.('Initializing SlimSAM-77 runtime...', 10);
  const ort = await import('onnxruntime-web/webgpu');
  ort.env.wasm.numThreads =
    typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 2)
      : 1;

  const [encBytes, decBytes] = await Promise.all([
    fetchCachedModelBytes(ENCODER_FILE, onProgress, 'SlimSAM encoder (8.5 MB)'),
    fetchCachedModelBytes(DECODER_FILE, onProgress, 'SlimSAM decoder (4.7 MB)'),
  ]);

  onProgress?.('Compiling SlimSAM-77 ONNX sessions...', 38);
  const opts: import('onnxruntime-web/webgpu').InferenceSession.SessionOptions = {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  };
  const [encoder, decoder] = await Promise.all([
    ort.InferenceSession.create(encBytes, opts),
    ort.InferenceSession.create(decBytes, opts),
  ]);

  ortRef = ort;
  encoderSession = encoder;
  decoderSession = decoder;
  return { ort, encoder, decoder };
}

/**
 * Sample an axial slice at normalized W into a [1, 3, 1024, 1024] ImageNet-normalized tensor
 * using the active clinical Window/Level so SlimSAM sees the exact anatomical contrast on screen.
 */
function buildSamSliceTensor(
  ort: OrtModule,
  vol: VolumeData,
  sliceZ: number,
  windowCenter: number,
  windowWidth: number,
): OrtTensor {
  const [nx, ny] = vol.geometry.dimensions;
  const strideZ = nx * ny;
  const zOff = clampInt(sliceZ, 0, vol.geometry.dimensions[2] - 1) * strideZ;
  const wlMin = windowCenter - windowWidth * 0.5;
  const invWl = 255 / Math.max(1e-3, windowWidth);

  const planePixels = SAM_INPUT_SIZE * SAM_INPUT_SIZE;
  const data = new Float32Array(3 * planePixels);
  const rBase = 0;
  const gBase = planePixels;
  const bBase = planePixels * 2;
  const invStdR = 1 / IMAGENET_STD[0];
  const invStdG = 1 / IMAGENET_STD[1];
  const invStdB = 1 / IMAGENET_STD[2];

  const scalars = vol.scalars;
  const scaleX = nx / SAM_INPUT_SIZE;
  const scaleY = ny / SAM_INPUT_SIZE;

  for (let py = 0; py < SAM_INPUT_SIZE; py++) {
    const fy = (py + 0.5) * scaleY - 0.5;
    const y0 = clampInt(Math.floor(fy), 0, ny - 1);
    const y1 = Math.min(ny - 1, y0 + 1);
    const ty = clamp(fy - y0, 0, 1);
    const y0Off = zOff + y0 * nx;
    const y1Off = zOff + y1 * nx;
    const rowOff = py * SAM_INPUT_SIZE;

    for (let px = 0; px < SAM_INPUT_SIZE; px++) {
      const fx = (px + 0.5) * scaleX - 0.5;
      const x0 = clampInt(Math.floor(fx), 0, nx - 1);
      const x1 = Math.min(nx - 1, x0 + 1);
      const tx = clamp(fx - x0, 0, 1);

      const s00 = scalars[y0Off + x0];
      const s10 = scalars[y0Off + x1];
      const s01 = scalars[y1Off + x0];
      const s11 = scalars[y1Off + x1];
      const s = (s00 + (s10 - s00) * tx) * (1 - ty) + (s01 + (s11 - s01) * tx) * ty;

      const gray = clamp((s - wlMin) * invWl, 0, 255);
      const idx = rowOff + px;
      data[rBase + idx] = (gray - IMAGENET_MEAN[0]) * invStdR;
      data[gBase + idx] = (gray - IMAGENET_MEAN[1]) * invStdG;
      data[bBase + idx] = (gray - IMAGENET_MEAN[2]) * invStdB;
    }
  }

  return new ort.Tensor('float32', data, [1, 3, SAM_INPUT_SIZE, SAM_INPUT_SIZE]);
}

function selectBestLesionMask(
  predMasks: Float32Array,
  iouScores: Float32Array,
  seedMaskX: number,
  seedMaskY: number,
): Uint8Array {
  const maskPixels = SAM_MASK_SIZE * SAM_MASK_SIZE;
  let bestIdx = 0;
  let bestScore = -Infinity;

  for (let m = 0; m < 3; m++) {
    const off = m * maskPixels;
    let area = 0;
    for (let i = 0; i < maskPixels; i++) {
      if (predMasks[off + i] > 0) area++;
    }
    const frac = area / maskPixels;
    const containsSeed = predMasks[off + seedMaskY * SAM_MASK_SIZE + seedMaskX] > 0;
    // Prefer lesion-scale masks (0.02%..32% of slice) containing the clicked seed
    let score = iouScores[m] ?? 0;
    if (containsSeed) score += 0.35;
    if (frac < 0.00015 || frac > 0.38) score -= 0.75;
    if (frac > 0.0004 && frac < 0.16) score += 0.18;
    if (score > bestScore) {
      bestScore = score;
      bestIdx = m;
    }
  }

  const out = new Uint8Array(maskPixels);
  const off = bestIdx * maskPixels;
  for (let i = 0; i < maskPixels; i++) {
    if (predMasks[off + i] > 0) out[i] = 1;
  }

  // Keep only the 2D connected component containing the clicked seed so distant islands are excluded
  const seedIdx = seedMaskY * SAM_MASK_SIZE + seedMaskX;
  if (out[seedIdx]) {
    const kept = new Uint8Array(maskPixels);
    const queue = new Int32Array(maskPixels);
    let head = 0;
    let tail = 0;
    kept[seedIdx] = 1;
    queue[tail++] = seedIdx;
    while (head < tail) {
      const cur = queue[head++];
      const cy = Math.floor(cur / SAM_MASK_SIZE);
      const cx = cur - cy * SAM_MASK_SIZE;
      if (cx > 0 && out[cur - 1] && !kept[cur - 1]) {
        kept[cur - 1] = 1;
        queue[tail++] = cur - 1;
      }
      if (cx + 1 < SAM_MASK_SIZE && out[cur + 1] && !kept[cur + 1]) {
        kept[cur + 1] = 1;
        queue[tail++] = cur + 1;
      }
      if (cy > 0 && out[cur - SAM_MASK_SIZE] && !kept[cur - SAM_MASK_SIZE]) {
        kept[cur - SAM_MASK_SIZE] = 1;
        queue[tail++] = cur - SAM_MASK_SIZE;
      }
      if (cy + 1 < SAM_MASK_SIZE && out[cur + SAM_MASK_SIZE] && !kept[cur + SAM_MASK_SIZE]) {
        kept[cur + SAM_MASK_SIZE] = 1;
        queue[tail++] = cur + SAM_MASK_SIZE;
      }
    }
    return kept;
  }

  return out;
}

/**
 * Segment a 3D lesion from a single 2D click using local SlimSAM-77 ONNX +
 * intensity-calibrated 3D cross-slice propagation & organic smoothing.
 */
export async function segmentLesionWithSlimSam(args: {
  primaryVolume: VolumeData;
  petVolume: VolumeData | null;
  seedUvw: Vec3;
  windowCenter: number;
  windowWidth: number;
  onProgress?: (msg: string, pct: number) => void;
}): Promise<SeedLesionResult> {
  const { primaryVolume, petVolume, seedUvw, windowCenter, windowWidth, onProgress } = args;
  const startedMs = Date.now();

  const { ort, encoder, decoder } = await ensureSamSessions(onProgress);

  const [rnx, rny, rnz] = primaryVolume.geometry.dimensions;
  const seedSliceRaw = clampInt(Math.floor(seedUvw[2] * rnz), 0, rnz - 1);
  const embedKey = `${primaryVolume.id}:${seedSliceRaw}:${Math.round(windowCenter)}:${Math.round(windowWidth)}`;

  let imageEmbeddings: OrtTensor;
  let imagePositionalEmbeddings: OrtTensor;

  if (cachedEmbedding && cachedEmbedding.key === embedKey) {
    onProgress?.('Reusing cached slice embedding...', 65);
    imageEmbeddings = cachedEmbedding.imageEmbeddings;
    imagePositionalEmbeddings = cachedEmbedding.imagePositionalEmbeddings;
  } else {
    onProgress?.('Encoding axial slice with SlimSAM-77...', 55);
    const pixelValues = buildSamSliceTensor(ort, primaryVolume, seedSliceRaw, windowCenter, windowWidth);
    const encOut = await encoder.run({ pixel_values: pixelValues });
    imageEmbeddings = encOut.image_embeddings;
    imagePositionalEmbeddings = encOut.image_positional_embeddings;
    cachedEmbedding = { key: embedKey, imageEmbeddings, imagePositionalEmbeddings };
  }

  onProgress?.('Decoding lesion mask...', 76);
  const ptX = clamp(seedUvw[0] * SAM_INPUT_SIZE, 1, SAM_INPUT_SIZE - 2);
  const ptY = clamp(seedUvw[1] * SAM_INPUT_SIZE, 1, SAM_INPUT_SIZE - 2);
  const inputPoints = new ort.Tensor('float32', new Float32Array([ptX, ptY]), [1, 1, 1, 2]);
  const inputLabels = new ort.Tensor('int64', BigInt64Array.from([1n]), [1, 1, 1]);

  const decOut = await decoder.run({
    input_points: inputPoints,
    input_labels: inputLabels,
    image_embeddings: imageEmbeddings,
    image_positional_embeddings: imagePositionalEmbeddings,
  });

  const predMasks = decOut.pred_masks.data as Float32Array;
  const iouScores = decOut.iou_scores.data as Float32Array;
  const seedMaskX = clampInt(Math.floor(seedUvw[0] * SAM_MASK_SIZE), 0, SAM_MASK_SIZE - 1);
  const seedMaskY = clampInt(Math.floor(seedUvw[1] * SAM_MASK_SIZE), 0, SAM_MASK_SIZE - 1);
  const mask2d = selectBestLesionMask(predMasks, iouScores, seedMaskX, seedMaskY);

  onProgress?.('Propagating SlimSAM contour into 3D...', 88);

  // Build crisp working 3D SEG grid (max 192 per axis)
  const maxRef = Math.max(rnx, rny, rnz);
  const scale = maxRef > 192 ? 192 / maxRef : 1.0;
  const nx = Math.max(16, Math.round(rnx * scale));
  const ny = Math.max(16, Math.round(rny * scale));
  const nz = Math.max(16, Math.round(rnz * scale));
  const sx = (primaryVolume.geometry.spacingMm[0] * rnx) / nx;
  const sy = (primaryVolume.geometry.spacingMm[1] * rny) / ny;
  const sz = (primaryVolume.geometry.spacingMm[2] * rnz) / nz;
  const strideZ = nx * ny;
  const scalars = new Uint8Array(nx * ny * nz);

  const readPrimary = (gx: number, gy: number, gz: number): number => {
    const rx = clampInt(Math.floor(((gx + 0.5) / nx) * rnx), 0, rnx - 1);
    const ry = clampInt(Math.floor(((gy + 0.5) / ny) * rny), 0, rny - 1);
    const rz = clampInt(Math.floor(((gz + 0.5) / nz) * rnz), 0, rnz - 1);
    return primaryVolume.scalars[rx + ry * rnx + rz * rnx * rny];
  };

  const seedZ = clampInt(Math.floor(seedUvw[2] * nz), 0, nz - 1);
  const seedVals: number[] = [];
  let minX = nx;
  let maxX = -1;
  let minY = ny;
  let maxY = -1;
  let seedSliceCount = 0;

  for (let y = 0; y < ny; y++) {
    const my = clampInt(Math.floor(((y + 0.5) / ny) * SAM_MASK_SIZE), 0, SAM_MASK_SIZE - 1);
    const mRow = my * SAM_MASK_SIZE;
    for (let x = 0; x < nx; x++) {
      const mx = clampInt(Math.floor(((x + 0.5) / nx) * SAM_MASK_SIZE), 0, SAM_MASK_SIZE - 1);
      if (mask2d[mRow + mx]) {
        scalars[x + y * nx + seedZ * strideZ] = 1;
        seedVals.push(readPrimary(x, y, seedZ));
        seedSliceCount++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  // Fallback single voxel if SAM returned empty
  if (seedSliceCount === 0) {
    const gx = clampInt(Math.floor(seedUvw[0] * nx), 0, nx - 1);
    const gy = clampInt(Math.floor(seedUvw[1] * ny), 0, ny - 1);
    scalars[gx + gy * nx + seedZ * strideZ] = 1;
    seedVals.push(readPrimary(gx, gy, seedZ));
    minX = maxX = gx;
    minY = maxY = gy;
    seedSliceCount = 1;
  }

  seedVals.sort((a, b) => a - b);
  const q15 = seedVals[Math.floor(seedVals.length * 0.15)] ?? seedVals[0];
  const q85 = seedVals[Math.floor(seedVals.length * 0.85)] ?? seedVals[seedVals.length - 1];
  const iqr = Math.max(1e-3, q85 - q15);
  const margin = primaryVolume.modality === 'CT' ? clamp(iqr * 0.65, 38, 125) : clamp(iqr * 0.65, 20, 220);
  const loBound = q15 - margin;
  const hiBound = q85 + margin;

  // Estimate maximum Z extent proportional to in-plane lesion diameter
  const inPlaneDiamMm = Math.max((maxX - minX + 1) * sx, (maxY - minY + 1) * sy, 12);
  const maxZRadiusMm = clamp(inPlaneDiamMm * 0.85, 14, 65);
  const maxZSteps = Math.max(1, Math.ceil(maxZRadiusMm / sz));
  const padXY = Math.max(4, Math.ceil(10 / Math.min(sx, sy)));
  const x0 = Math.max(0, minX - padXY);
  const x1 = Math.min(nx - 1, maxX + padXY);
  const y0 = Math.max(0, minY - padXY);
  const y1 = Math.min(ny - 1, maxY + padXY);
  let minZ = seedZ;
  let maxZ = seedZ;

  // Propagate upward (+1) and downward (-1) using previous slice mask as overlapping spatial prior
  const sliceQueue = new Int32Array(nx * ny);
  for (const dir of [-1, 1] as const) {
    let prevArea = seedSliceCount;
    for (let step = 1; step <= maxZSteps; step++) {
      const z = seedZ + dir * step;
      if (z < 0 || z >= nz) break;
      const prevZ = z - dir;
      const zOff = z * strideZ;
      const prevOff = prevZ * strideZ;

      let head = 0;
      let tail = 0;
      const visited = new Uint8Array(nx * ny);

      // Seed from overlapping intensity-matched pixels in previous slice
      for (let y = y0; y <= y1; y++) {
        const row = y * nx;
        for (let x = x0; x <= x1; x++) {
          const li = row + x;
          if (!scalars[prevOff + li]) continue;
          const v = readPrimary(x, y, z);
          if (v >= loBound && v <= hiBound) {
            visited[li] = 1;
            scalars[zOff + li] = 1;
            sliceQueue[tail++] = li;
          }
        }
      }

      // Dilate up to 2 pixels outward inside matching intensity to follow curved lesion walls
      const maxSliceArea = Math.min(Math.round(seedSliceCount * 1.45), Math.round(prevArea * 1.35) + 12);
      let area = tail;
      while (head < tail && area < maxSliceArea) {
        const cur = sliceQueue[head++];
        const cy = Math.floor(cur / nx);
        const cx = cur - cy * nx;
        const nbs = [
          [cx - 1, cy],
          [cx + 1, cy],
          [cx, cy - 1],
          [cx, cy + 1],
        ];
        for (const [gx, gy] of nbs) {
          if (gx < x0 || gx > x1 || gy < y0 || gy > y1) continue;
          const nli = gy * nx + gx;
          if (visited[nli]) continue;
          // Require neighbor to be within 2 pixels of previous slice footprint
          const nearPrev =
            scalars[prevOff + nli] ||
            (gx > 0 && scalars[prevOff + nli - 1]) ||
            (gx + 1 < nx && scalars[prevOff + nli + 1]) ||
            (gy > 0 && scalars[prevOff + nli - nx]) ||
            (gy + 1 < ny && scalars[prevOff + nli + nx]);
          if (!nearPrev) continue;
          visited[nli] = 1;
          const v = readPrimary(gx, gy, z);
          if (v >= loBound && v <= hiBound) {
            scalars[zOff + nli] = 1;
            sliceQueue[tail++] = nli;
            area++;
            if (area >= maxSliceArea) break;
          }
        }
      }

      if (area < 5) {
        for (let y = y0; y <= y1; y++) {
          const row = zOff + y * nx;
          for (let x = x0; x <= x1; x++) scalars[row + x] = 0;
        }
        break;
      }
      prevArea = area;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
  }

  // 1-pass 3D separable smoothing inside the lesion bounding box for organic surfaces
  const z0 = Math.max(0, minZ - 1);
  const z1 = Math.min(nz - 1, maxZ + 1);
  const bx = x1 - x0 + 1;
  const by = y1 - y0 + 1;
  const bz = z1 - z0 + 1;
  const bStrideZ = bx * by;
  const fieldA = new Float32Array(bx * by * bz);
  const fieldB = new Float32Array(bx * by * bz);
  for (let z = z0; z <= z1; z++) {
    const lZ = (z - z0) * bStrideZ;
    const gZ = z * strideZ;
    for (let y = y0; y <= y1; y++) {
      const lRow = lZ + (y - y0) * bx;
      const gRow = gZ + y * nx;
      for (let x = x0; x <= x1; x++) {
        fieldA[lRow + (x - x0)] = scalars[gRow + x] ? 1.0 : 0.0;
      }
    }
  }
  for (let z = 0; z < bz; z++) {
    const zOff = z * bStrideZ;
    for (let y = 0; y < by; y++) {
      const row = zOff + y * bx;
      for (let x = 0; x < bx; x++) {
        const i = row + x;
        fieldB[i] =
          0.25 * (x > 0 ? fieldA[i - 1] : fieldA[i]) +
          0.5 * fieldA[i] +
          0.25 * (x + 1 < bx ? fieldA[i + 1] : fieldA[i]);
      }
    }
  }
  for (let z = 0; z < bz; z++) {
    const zOff = z * bStrideZ;
    for (let y = 0; y < by; y++) {
      const row = zOff + y * bx;
      for (let x = 0; x < bx; x++) {
        const i = row + x;
        fieldA[i] =
          0.25 * (y > 0 ? fieldB[i - bx] : fieldB[i]) +
          0.5 * fieldB[i] +
          0.25 * (y + 1 < by ? fieldB[i + bx] : fieldB[i]);
      }
    }
  }
  let sumX = 0;
  let sumY = 0;
  let sumZ = 0;
  let count = 0;
  for (let z = 0; z < bz; z++) {
    const zOff = z * bStrideZ;
    const gZ = (z + z0) * strideZ;
    for (let y = 0; y < by; y++) {
      const row = zOff + y * bx;
      const gRow = gZ + (y + y0) * nx;
      for (let x = 0; x < bx; x++) {
        const i = row + x;
        const v =
          0.25 * (z > 0 ? fieldA[i - bStrideZ] : fieldA[i]) +
          0.5 * fieldA[i] +
          0.25 * (z + 1 < bz ? fieldA[i + bStrideZ] : fieldA[i]);
        const keep = v >= 0.45 ? 1 : 0;
        scalars[gRow + (x + x0)] = keep;
        if (keep) {
          sumX += x + x0;
          sumY += y + y0;
          sumZ += z + z0;
          count++;
        }
      }
    }
  }

  const labelName = 'SlimSAM 3D Lesion';
  const segVolume: VolumeData = {
    id: `slimsam-lesion:${primaryVolume.id}:${Date.now()}`,
    label: labelName,
    modality: 'SEG',
    studyInstanceUID: primaryVolume.studyInstanceUID,
    seriesInstanceUID: `${primaryVolume.seriesInstanceUID}.slimsam-lesion`,
    studyDate: primaryVolume.studyDate,
    patientName: primaryVolume.patientName,
    patientId: primaryVolume.patientId,
    geometry: {
      ...primaryVolume.geometry,
      dimensions: [nx, ny, nz] as Vec3,
      spacingMm: [sx, sy, sz] as Vec3,
    },
    scalars,
    scalarMin: 0,
    scalarMax: 1,
    defaultWindowCenter: 0.5,
    defaultWindowWidth: 1,
    segmentLabels: [
      {
        id: 1,
        name: labelName,
        color: [0.95, 0.28, 0.34] as Vec3,
        opacity: 0.92,
        visible: true,
      },
    ],
    sliceCount: nz,
    loadTimeMs: Math.max(1, Date.now() - startedMs),
    transferSyntaxSummary: 'SlimSAM-77 Local ONNX 3D Lesion',
  };

  const stats = computeSegmentVolumetrics(segVolume, primaryVolume, petVolume).get(1);
  const safeCount = Math.max(1, count);
  const centroidUvw: Vec3 = [
    clamp((sumX / safeCount + 0.5) / nx, 0.02, 0.98),
    clamp((sumY / safeCount + 0.5) / ny, 0.02, 0.98),
    clamp(
      stats?.recistCaliper ? stats.recistCaliper.sliceW : (sumZ / safeCount + 0.5) / nz,
      0.02,
      0.98,
    ),
  ];

  const volumeMl = Number((stats?.volumeMl ?? 0).toFixed(1));
  const recistLongMm = Number((stats?.recistLongMm ?? 0).toFixed(1));
  const recistShortMm = Number((stats?.recistShortMm ?? 0).toFixed(1));
  const suvMax = stats?.suvMax !== null && stats?.suvMax !== undefined ? Number(stats.suvMax.toFixed(1)) : null;
  const tlg = stats?.tlg !== null && stats?.tlg !== undefined ? Number(stats.tlg.toFixed(1)) : null;
  const suvPart = suvMax !== null && suvMax > 0.5 ? ` · SUVmax ${suvMax}` : '';
  const summary = `SlimSAM RECIST ${Math.round(recistLongMm)}×${Math.round(recistShortMm)} mm · ${volumeMl} mL${suvPart}`;

  onProgress?.('SlimSAM 3D lesion ready', 100);
  return {
    segVolume,
    seedUvw,
    centroidUvw,
    volumeMl,
    recistLongMm,
    recistShortMm,
    recistCaliper: stats?.recistCaliper ?? null,
    meanScalar: stats?.meanScalar ?? null,
    suvMax,
    tlg,
    mode: primaryVolume.modality === 'CT' ? 'ct-hu' : 'mr-intensity',
    summary,
  };
}
