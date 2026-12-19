import { resolveModelUrl } from '../config';
import { mat4TransformPoint } from '../core/math';
import type { Vec3, VolumeData } from '../core/types';
import { TOTALSEG_CT_LABELS } from './smartPresets';

export type TotalSegProgressCallback = (msg: string, pct: number) => void;

export interface TotalSegCtStats {
  elapsedMs: number;
  organsDetected: number;
}

export interface TotalSegCtResult {
  segVolume: VolumeData;
  softPosteriors: Uint8Array;
  softDims: Vec3;
  stats: TotalSegCtStats;
}

type OrtModule = typeof import('onnxruntime-web/webgpu');
type OrtInferenceSession = import('onnxruntime-web/webgpu').InferenceSession;

const CACHE_NAME = 'kinesis-models-v1';
const MODEL_URL = resolveModelUrl('totalseg_3mm_webgpu.onnx');

// Exact verified patch dimensions & nnU-Net CTNormalization constants from total_3mm_297
const PATCH_Z = 112; // I -> S (+Z in LPS)
const PATCH_Y = 112; // P -> A (-Y in LPS)
const PATCH_X = 128; // L -> R (-X in LPS)
const PATCH_VOXELS = PATCH_Z * PATCH_Y * PATCH_X;
const ISO_MM = 3.0;

const CT_CLIP_MIN = -1004.0;
const CT_CLIP_MAX = 1588.0;
const CT_NORM_MEAN = -50.38697721419439;
const CT_NORM_INV_STD = 1.0 / 503.39235619144;
const AIR_PAD_HU = -1000.0;

const TOTAL_CLASSES = 117;
const NUM_GROUPS = 16;

/**
 * 33 high-value clinical TotalSegmentator v2 organ IDs (1..117) selected via `secili`
 * and mapped onto 16 clean anatomical compartments (TOTALSEG_CT_LABELS 1..16).
 */
const SECILI_IDS: readonly number[] = [
  90, // Brain -> 1
  91, // Skull -> 2
  79, // Spinal Cord -> 4
  50, // C1 -> 3
  49, // C2 -> 3
  48, // C3 -> 3
  47, // C4 -> 3
  46, // C5 -> 3
  45, // C6 -> 3
  44, // C7 -> 3
  57, // Common Carotid R -> 5
  58, // Common Carotid L -> 5
  55, // Subclavian R -> 5
  56, // Subclavian L -> 5
  54, // Brachiocephalic -> 6
  52, // Aorta -> 6
  51, // Heart -> 7
  16, // Trachea -> 8
  15, // Esophagus -> 10
  17, // Thyroid -> 9
  73, // Clavicle L -> 12
  74, // Clavicle R -> 12
  10, // Lung UL L -> 11
  11, // Lung LL L -> 11
  12, // Lung UL R -> 11
  13, // Lung ML R -> 11
  14, // Lung LL R -> 11
  5,  // Liver -> 13
  1,  // Spleen -> 14
  2,  // Kidney R -> 15
  3,  // Kidney L -> 15
  6,  // Stomach -> 16
  7,  // Pancreas -> 16
];

// Parallel array mapping each index i in SECILI_IDS -> clinical group ID in 1..16.
const SECILI_TO_GROUP = new Uint8Array([
  1,  // 90: Brain
  2,  // 91: Skull
  4,  // 79: Spinal Cord
  3, 3, 3, 3, 3, 3, 3, // 50..44: C1..C7 Spine
  5, 5, 5, 5, // 57, 58, 55, 56: Carotid & Subclavian Arteries
  6, 6, // 54, 52: Brachiocephalic & Aorta
  7,  // 51: Heart
  8,  // 16: Trachea & Airway
  10, // 15: Esophagus
  9,  // 17: Thyroid
  12, 12, // 73, 74: Clavicles & Ribs
  11, 11, 11, 11, 11, // 10..14: Lungs (5 lobes)
  13, // 5: Liver
  14, // 1: Spleen
  15, 15, // 2, 3: Kidneys
  16, 16, // 6, 7: Upper GI & Pancreas
]);

// Map each clinical group (1..16) to its continuous 4-channel softPosterior index:
//   0 (R) = Skeleton       [Skull(2), Spine(3), Clavicles/Ribs(12)]
//   1 (G) = Vascular       [Carotids(5), Aorta(6), Heart(7)]
//   2 (B) = Brain & Organs [Brain(1), Cord(4), Thyroid(9), Esophagus(10), Liver(13), Spleen(14), Kidneys(15), UpperGI(16)]
//   3 (A) = Airways & Lungs[Trachea(8), Lungs(11)]
const GROUP_TO_SOFT_CHAN = new Uint8Array([
  255, // 0: background (unused)
  2, // 1: Brain -> B
  0, // 2: Skull -> R
  0, // 3: Spine -> R
  2, // 4: Spinal Cord -> B
  1, // 5: Carotid & Subclavian -> G
  1, // 6: Aorta & Brachiocephalic -> G
  1, // 7: Heart -> G
  3, // 8: Trachea & Airway -> A
  2, // 9: Thyroid -> B
  2, // 10: Esophagus -> B
  3, // 11: Lungs -> A
  0, // 12: Clavicles & Ribs -> R
  2, // 13: Liver -> B
  2, // 14: Spleen -> B
  2, // 15: Kidneys -> B
  2, // 16: Upper GI & Pancreas -> B
]);

let cachedOrt: OrtModule | null = null;
let cachedSessionPromise: Promise<OrtInferenceSession> | null = null;
let cachedSessionProvider: 'webgpu' | 'wasm' = 'webgpu';

function clampNum(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clampByte(v: number): number {
  if (v <= 0) return 0;
  if (v >= 1) return 255;
  return Math.round(v * 255);
}

function yieldFrame(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

function buildSeciliAndDigerArrays(): {
  secili: BigInt64Array;
  diger: BigInt64Array;
} {
  const seciliSet = new Set<number>(SECILI_IDS);
  const secili = new BigInt64Array(SECILI_IDS.length);
  for (let i = 0; i < SECILI_IDS.length; i++) {
    secili[i] = BigInt(SECILI_IDS[i]);
  }

  const digerList: number[] = [];
  for (let cls = 1; cls <= TOTAL_CLASSES; cls++) {
    if (!seciliSet.has(cls)) {
      digerList.push(cls);
    }
  }
  const diger = new BigInt64Array(digerList.length);
  for (let i = 0; i < digerList.length; i++) {
    diger[i] = BigInt(digerList[i]);
  }

  return { secili, diger };
}

/**
 * Lazy-load `onnxruntime-web/webgpu` and configure WASM binary resolution cleanly for Vite.
 */
async function loadOrtWebGpu(): Promise<OrtModule> {
  if (cachedOrt) return cachedOrt;

  const ort = await import('onnxruntime-web/webgpu');

  // Resolve local bundled WASM asset via Vite so WebGPU/WASM EP stays 100% offline-capable.
  try {
    const wasmMod = await import(
      'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url'
    );
    if (wasmMod?.default) {
      const resolvedUrl =
        typeof window !== 'undefined'
          ? new URL(wasmMod.default, window.location.href).href
          : wasmMod.default;
      ort.env.wasm.wasmPaths = { wasm: resolvedUrl };
    }
  } catch {
    // Allow ORT default wasmPaths resolution if bundler handles assets differently.
  }

  if (typeof self !== 'undefined' && !self.crossOriginIsolated) {
    ort.env.wasm.numThreads = 1;
  }

  cachedOrt = ort;
  return ort;
}

/**
 * Fetch TotalSegmentator 3 mm ONNX model with streaming progress and browser Cache API persistence.
 */
async function fetchModelWithCache(
  onProgress?: TotalSegProgressCallback,
): Promise<ArrayBuffer> {
  const hasCaches = typeof caches !== 'undefined';

  if (hasCaches) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(MODEL_URL);
      if (cached && cached.ok) {
        onProgress?.('Loaded TotalSegmentator 3 mm model from browser cache', 18);
        return await cached.arrayBuffer();
      }
    } catch {
      // Cache API unavailable (e.g., private browsing or restricted origin); fall through to network.
    }
  }

  onProgress?.('Downloading TotalSegmentator 3 mm WebGPU model (63 MB)...', 2);
  const response = await fetch(MODEL_URL);
  if (!response.ok) {
    throw new Error(
      `Failed to fetch TotalSegmentator model (${MODEL_URL}): HTTP ${response.status}`,
    );
  }

  const contentLengthHeader = response.headers.get('content-length');
  const totalBytes = contentLengthHeader ? Number.parseInt(contentLengthHeader, 10) : 66_259_430;

  let modelBytes: Uint8Array;

  if (response.body) {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let receivedBytes = 0;
    let lastReportPct = -1;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        chunks.push(value);
        receivedBytes += value.byteLength;
        const frac = totalBytes > 0 ? Math.min(1, receivedBytes / totalBytes) : 0.5;
        const pct = Math.round(2 + frac * 16);
        if (pct !== lastReportPct) {
          lastReportPct = pct;
          const mbDone = (receivedBytes / (1024 * 1024)).toFixed(1);
          const mbTotal = (Math.max(totalBytes, receivedBytes) / (1024 * 1024)).toFixed(1);
          onProgress?.(`Downloading TotalSegmentator 3 mm (${mbDone} / ${mbTotal} MB)...`, pct);
        }
      }
    }

    modelBytes = new Uint8Array(receivedBytes);
    let offset = 0;
    for (const chunk of chunks) {
      modelBytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    modelBytes = new Uint8Array(await response.arrayBuffer());
  }

  if (hasCaches) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cacheCopy = new Uint8Array(modelBytes.byteLength);
      cacheCopy.set(modelBytes);
      await cache.put(
        MODEL_URL,
        new Response(cacheCopy, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(cacheCopy.byteLength),
          },
        }),
      );
    } catch {
      // Ignore storage quota errors gracefully.
    }
  }

  onProgress?.('TotalSegmentator 3 mm model ready', 20);
  return modelBytes.buffer as ArrayBuffer;
}

async function getOrCreateSession(
  ort: OrtModule,
  onProgress?: TotalSegProgressCallback,
): Promise<OrtInferenceSession> {
  if (cachedSessionPromise) {
    onProgress?.(
      `Reusing cached TotalSegmentator (${cachedSessionProvider.toUpperCase()}) session...`,
      26,
    );
    return cachedSessionPromise;
  }

  cachedSessionPromise = (async () => {
    const modelBuffer = await fetchModelWithCache(onProgress);
    const modelUint8 = new Uint8Array(modelBuffer);

    onProgress?.('Initializing WebGPU ONNX Runtime session...', 24);
    await yieldFrame();

    try {
      const session = await ort.InferenceSession.create(modelUint8, {
        executionProviders: ['webgpu', 'wasm'],
        graphOptimizationLevel: 'all',
      });
      cachedSessionProvider = 'webgpu';
      return session;
    } catch {
      onProgress?.('WebGPU EP unavailable; falling back to WASM SIMD...', 25);
      const session = await ort.InferenceSession.create(modelUint8, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      cachedSessionProvider = 'wasm';
      return session;
    }
  })().catch((err) => {
    cachedSessionPromise = null;
    throw err;
  });

  return cachedSessionPromise;
}

interface RasGridSpec {
  gridZ: number;
  gridY: number;
  gridX: number;
  // LPS coordinates corresponding to grid voxel (0, 0, 0):
  //   lpsZ(gz) = originLpsZ + gz * ISO_MM  (I -> S)
  //   lpsY(gy) = originLpsY - gy * ISO_MM  (P -> A)
  //   lpsX(gx) = originLpsX - gx * ISO_MM  (L -> R)
  originLpsX: number;
  originLpsY: number;
  originLpsZ: number;
}

function buildRasGridSpec(ctVolume: VolumeData): RasGridSpec {
  const { boundsMinMm, boundsMaxMm } = ctVolume.geometry;
  const extX = Math.max(1.0, boundsMaxMm[0] - boundsMinMm[0]);
  const extY = Math.max(1.0, boundsMaxMm[1] - boundsMinMm[1]);
  const extZ = Math.max(1.0, boundsMaxMm[2] - boundsMinMm[2]);

  const gridZ = Math.max(PATCH_Z, Math.ceil(extZ / ISO_MM) + 1);
  const gridY = Math.max(PATCH_Y, Math.ceil(extY / ISO_MM) + 1);
  const gridX = Math.max(PATCH_X, Math.ceil(extX / ISO_MM) + 1);

  const cx = 0.5 * (boundsMinMm[0] + boundsMaxMm[0]);
  const cy = 0.5 * (boundsMinMm[1] + boundsMaxMm[1]);
  const cz = 0.5 * (boundsMinMm[2] + boundsMaxMm[2]);

  // Center the 3 mm RAS grid symmetrically on the CT physical center.
  const originLpsZ = cz - (gridZ - 1) * 0.5 * ISO_MM;
  const originLpsY = cy + (gridY - 1) * 0.5 * ISO_MM;
  const originLpsX = cx + (gridX - 1) * 0.5 * ISO_MM;

  return { gridZ, gridY, gridX, originLpsX, originLpsY, originLpsZ };
}

function computeTileStarts(gridLen: number, patchLen: number): number[] {
  if (gridLen <= patchLen) return [0];
  const maxStart = gridLen - patchLen;
  const step = Math.max(1, Math.floor(patchLen * 0.65)); // ~35% overlap for seamless blending
  const count = Math.ceil(maxStart / step) + 1;
  const starts: number[] = [];
  for (let i = 0; i < count; i++) {
    starts.push(Math.round((i * maxStart) / (count - 1)));
  }
  return starts;
}

/**
 * Sample a 112x112x128 3.0 mm RAS patch starting at (zStart, yStart, xStart) in the
 * full RAS grid, applying trilinear interpolation and exact nnU-Net CTNormalization.
 */
function sampleRasPatchNormalized(
  ctVolume: VolumeData,
  ras: RasGridSpec,
  zStart: number,
  yStart: number,
  xStart: number,
  outPatch: Float32Array,
): void {
  const [nx, ny, nz] = ctVolume.geometry.dimensions;
  const worldToUvw = ctVolume.geometry.worldToUvw;
  const scalars = ctVolume.scalars;
  const strideY = nx;
  const strideZ = nx * ny;
  const nxM1 = nx - 1;
  const nyM1 = ny - 1;
  const nzM1 = nz - 1;

  // As px increments by +1 (L -> R), LPS X changes by -ISO_MM.
  const du_dx = -worldToUvw[0] * ISO_MM;
  const dv_dx = -worldToUvw[1] * ISO_MM;
  const dw_dx = -worldToUvw[2] * ISO_MM;

  const padNorm = (clampNum(AIR_PAD_HU, CT_CLIP_MIN, CT_CLIP_MAX) - CT_NORM_MEAN) * CT_NORM_INV_STD;

  let dstIdx = 0;
  for (let pz = 0; pz < PATCH_Z; pz++) {
    const wz = ras.originLpsZ + (zStart + pz) * ISO_MM;
    for (let py = 0; py < PATCH_Y; py++) {
      const wy = ras.originLpsY - (yStart + py) * ISO_MM;
      const wx0 = ras.originLpsX - xStart * ISO_MM;
      const uvw0 = mat4TransformPoint(worldToUvw, [wx0, wy, wz]);
      let u = uvw0[0];
      let v = uvw0[1];
      let t = uvw0[2];

      for (let px = 0; px < PATCH_X; px++) {
        if (u >= 0 && u <= 1 && v >= 0 && v <= 1 && t >= 0 && t <= 1) {
          const fi = clampNum(u * nx - 0.5, 0, nxM1);
          const fj = clampNum(v * ny - 0.5, 0, nyM1);
          const fk = clampNum(t * nz - 0.5, 0, nzM1);

          const x0 = Math.floor(fi);
          const y0 = Math.floor(fj);
          const z0 = Math.floor(fk);
          const x1 = x0 < nxM1 ? x0 + 1 : nxM1;
          const y1 = y0 < nyM1 ? y0 + 1 : nyM1;
          const z1 = z0 < nzM1 ? z0 + 1 : nzM1;

          const fx = fi - x0;
          const fy = fj - y0;
          const fz = fk - z0;
          const ox = 1 - fx;
          const oy = 1 - fy;
          const oz = 1 - fz;

          const y0Off = y0 * strideY;
          const y1Off = y1 * strideY;
          const z0Off = z0 * strideZ;
          const z1Off = z1 * strideZ;

          const c000 = scalars[x0 + y0Off + z0Off];
          const c100 = scalars[x1 + y0Off + z0Off];
          const c010 = scalars[x0 + y1Off + z0Off];
          const c110 = scalars[x1 + y1Off + z0Off];
          const c001 = scalars[x0 + y0Off + z1Off];
          const c101 = scalars[x1 + y0Off + z1Off];
          const c011 = scalars[x0 + y1Off + z1Off];
          const c111 = scalars[x1 + y1Off + z1Off];

          const c00 = c000 * ox + c100 * fx;
          const c10 = c010 * ox + c110 * fx;
          const c01 = c001 * ox + c101 * fx;
          const c11 = c011 * ox + c111 * fx;
          const hu = (c00 * oy + c10 * fy) * oz + (c01 * oy + c11 * fy) * fz;

          const clipped = hu < CT_CLIP_MIN ? CT_CLIP_MIN : hu > CT_CLIP_MAX ? CT_CLIP_MAX : hu;
          outPatch[dstIdx] = (clipped - CT_NORM_MEAN) * CT_NORM_INV_STD;
        } else {
          outPatch[dstIdx] = padNorm;
        }

        dstIdx++;
        u += du_dx;
        v += dv_dx;
        t += dw_dx;
      }
    }
  }
}

function makeCosineWindow1D(len: number): Float32Array {
  const w = new Float32Array(len);
  const denom = Math.max(1, len - 1);
  for (let i = 0; i < len; i++) {
    const s = Math.sin((Math.PI * i) / denom);
    w[i] = 0.08 + 0.92 * s * s;
  }
  return w;
}

/**
 * Decode a single-tile `olasilik` tensor `[1, S+2, 112, 112, 128]` directly into
 * discrete 1..16 organ labels and packed RGBA8UNORM 4-channel soft posteriors.
 */
function decodeSingleTileOlasilik(
  olasilik: Float32Array,
  numSecili: number,
): { rasLabels: Uint8Array; rasSoftPost: Uint8Array } {
  const rasLabels = new Uint8Array(PATCH_VOXELS);
  const rasSoftPost = new Uint8Array(PATCH_VOXELS * 4);
  const bgOffset = numSecili * PATCH_VOXELS;
  const otherOffset = (numSecili + 1) * PATCH_VOXELS;
  const groupProbs = new Float32Array(NUM_GROUPS + 1);

  for (let v = 0; v < PATCH_VOXELS; v++) {
    groupProbs.fill(0);

    for (let s = 0; s < numSecili; s++) {
      const p = olasilik[s * PATCH_VOXELS + v];
      groupProbs[SECILI_TO_GROUP[s]] += p;
    }

    const pBg = olasilik[bgOffset + v];
    const pOther = olasilik[otherOffset + v];
    const rejectThresh = pBg > pOther ? pBg : pOther;

    let bestGroup = 0;
    let bestProb = rejectThresh;
    let sR = 0;
    let sG = 0;
    let sB = 0;
    let sA = 0;

    for (let g = 1; g <= NUM_GROUPS; g++) {
      const pg = groupProbs[g];
      if (pg > bestProb) {
        bestProb = pg;
        bestGroup = g;
      }
      const ch = GROUP_TO_SOFT_CHAN[g];
      if (ch === 0) sR += pg;
      else if (ch === 1) sG += pg;
      else if (ch === 2) sB += pg;
      else if (ch === 3) sA += pg;
    }

    if (bestGroup > 0 && bestProb >= 0.15) {
      rasLabels[v] = bestGroup;
    }

    const off = v * 4;
    rasSoftPost[off] = clampByte(sR);
    rasSoftPost[off + 1] = clampByte(sG);
    rasSoftPost[off + 2] = clampByte(sB);
    rasSoftPost[off + 3] = clampByte(sA);
  }

  return { rasLabels, rasSoftPost };
}

function computeCompactNativeDims(
  nativeDims: Vec3,
  maxDim: number,
  maxVoxels: number,
): Vec3 {
  const [nx, ny, nz] = nativeDims;
  const largest = Math.max(nx, ny, nz);
  const scale = largest > maxDim ? maxDim / largest : 1.0;

  let gx = Math.max(16, Math.round(nx * scale));
  let gy = Math.max(16, Math.round(ny * scale));
  let gz = Math.max(16, Math.round(nz * scale));

  const voxels = gx * gy * gz;
  if (voxels > maxVoxels) {
    const vScale = Math.cbrt(maxVoxels / voxels);
    gx = Math.max(16, Math.floor(gx * vScale));
    gy = Math.max(16, Math.floor(gy * vScale));
    gz = Math.max(16, Math.floor(gz * vScale));
  }

  return [gx, gy, gz];
}

/**
 * Resample 3 mm RAS discrete labels back onto the exact native CT voxel grid `[nx, ny, nz]`.
 */
function resampleRasLabelsToNativeGrid(
  rasLabels: Uint8Array,
  ras: RasGridSpec,
  ctVolume: VolumeData,
): { labels: Uint8Array; organsDetected: number } {
  const [nx, ny, nz] = ctVolume.geometry.dimensions;
  const m = ctVolume.geometry.ijkToWorld;
  const { gridZ, gridY, gridX, originLpsX, originLpsY, originLpsZ } = ras;
  const invIso = 1.0 / ISO_MM;

  // lps -> ras continuous index:
  //   fz = (wz - originLpsZ) * invIso
  //   fy = (originLpsY - wy) * invIso
  //   fx = (originLpsX - wx) * invIso
  const dFx_dx = -m[0] * invIso;
  const dFy_dx = -m[1] * invIso;
  const dFz_dx = m[2] * invIso;

  const strideY = gridX;
  const strideZ = gridY * gridX;

  const labels = new Uint8Array(nx * ny * nz);
  const groupCounts = new Uint32Array(NUM_GROUPS + 1);

  let outIdx = 0;
  for (let iz = 0; iz < nz; iz++) {
    const zx = m[8] * iz + m[12];
    const zy = m[9] * iz + m[13];
    const zz = m[10] * iz + m[14];

    for (let iy = 0; iy < ny; iy++) {
      const wx0 = m[4] * iy + zx;
      const wy0 = m[5] * iy + zy;
      const wz0 = m[6] * iy + zz;

      let fx = (originLpsX - wx0) * invIso;
      let fy = (originLpsY - wy0) * invIso;
      let fz = (wz0 - originLpsZ) * invIso;

      for (let ix = 0; ix < nx; ix++) {
        const rx = Math.round(fx);
        const ry = Math.round(fy);
        const rz = Math.round(fz);

        if (rx >= 0 && rx < gridX && ry >= 0 && ry < gridY && rz >= 0 && rz < gridZ) {
          const grp = rasLabels[rz * strideZ + ry * strideY + rx];
          if (grp > 0 && grp <= NUM_GROUPS) {
            labels[outIdx] = grp;
            groupCounts[grp]++;
          }
        }

        outIdx++;
        fx += dFx_dx;
        fy += dFy_dx;
        fz += dFz_dx;
      }
    }
  }

  let organsDetected = 0;
  for (let g = 1; g <= NUM_GROUPS; g++) {
    if (groupCounts[g] >= 8) organsDetected++;
  }

  return { labels, organsDetected };
}

/**
 * Trilinearly resample 3 mm RAS RGBA8UNORM soft posteriors onto a compact <= 160
 * native-aligned grid matching `ctVolume.geometry` 1:1 in normalized UVW space.
 */
function resampleRasSoftPostToNativeGrid(
  rasSoftRgba: Uint8Array,
  ras: RasGridSpec,
  ctVolume: VolumeData,
): { softPosteriors: Uint8Array; softDims: Vec3 } {
  const softDims = computeCompactNativeDims(ctVolume.geometry.dimensions, 160, 2_800_000);
  const [gx, gy, gz] = softDims;
  const m = ctVolume.geometry.uvwToWorld;
  const { gridZ, gridY, gridX, originLpsX, originLpsY, originLpsZ } = ras;
  const invIso = 1.0 / ISO_MM;

  const du = 1.0 / gx;
  const dv = 1.0 / gy;
  const dt = 1.0 / gz;

  const dFx_dx = -m[0] * du * invIso;
  const dFy_dx = -m[1] * du * invIso;
  const dFz_dx = m[2] * du * invIso;

  const xM1 = gridX - 1;
  const yM1 = gridY - 1;
  const zM1 = gridZ - 1;
  const strideY = gridX * 4;
  const strideZ = gridY * gridX * 4;

  const out = new Uint8Array(gx * gy * gz * 4);
  let outOff = 0;

  for (let iz = 0; iz < gz; iz++) {
    const t = (iz + 0.5) * dt;
    const zx = m[8] * t + m[12];
    const zy = m[9] * t + m[13];
    const zz = m[10] * t + m[14];

    for (let iy = 0; iy < gy; iy++) {
      const v = (iy + 0.5) * dv;
      const u0 = 0.5 * du;
      const wx0 = m[0] * u0 + m[4] * v + zx;
      const wy0 = m[1] * u0 + m[5] * v + zy;
      const wz0 = m[2] * u0 + m[6] * v + zz;

      let fx = (originLpsX - wx0) * invIso;
      let fy = (originLpsY - wy0) * invIso;
      let fz = (wz0 - originLpsZ) * invIso;

      for (let ix = 0; ix < gx; ix++) {
        if (fx >= -0.5 && fx <= xM1 + 0.5 && fy >= -0.5 && fy <= yM1 + 0.5 && fz >= -0.5 && fz <= zM1 + 0.5) {
          const cx = clampNum(fx, 0, xM1);
          const cy = clampNum(fy, 0, yM1);
          const cz = clampNum(fz, 0, zM1);

          const x0 = Math.floor(cx);
          const y0 = Math.floor(cy);
          const z0 = Math.floor(cz);
          const x1 = x0 < xM1 ? x0 + 1 : xM1;
          const y1 = y0 < yM1 ? y0 + 1 : yM1;
          const z1 = z0 < zM1 ? z0 + 1 : zM1;

          const tx = cx - x0;
          const ty = cy - y0;
          const tz = cz - z0;
          const ox = 1 - tx;
          const oy = 1 - ty;
          const oz = 1 - tz;

          const w000 = oz * oy * ox;
          const w001 = oz * oy * tx;
          const w010 = oz * ty * ox;
          const w011 = oz * ty * tx;
          const w100 = tz * oy * ox;
          const w101 = tz * oy * tx;
          const w110 = tz * ty * ox;
          const w111 = tz * ty * tx;

          const z0Off = z0 * strideZ;
          const z1Off = z1 * strideZ;
          const y0Off = y0 * strideY;
          const y1Off = y1 * strideY;
          const x0Off = x0 * 4;
          const x1Off = x1 * 4;

          const i000 = z0Off + y0Off + x0Off;
          const i001 = z0Off + y0Off + x1Off;
          const i010 = z0Off + y1Off + x0Off;
          const i011 = z0Off + y1Off + x1Off;
          const i100 = z1Off + y0Off + x0Off;
          const i101 = z1Off + y0Off + x1Off;
          const i110 = z1Off + y1Off + x0Off;
          const i111 = z1Off + y1Off + x1Off;

          for (let c = 0; c < 4; c++) {
            const val =
              rasSoftRgba[i000 + c] * w000 +
              rasSoftRgba[i001 + c] * w001 +
              rasSoftRgba[i010 + c] * w010 +
              rasSoftRgba[i011 + c] * w011 +
              rasSoftRgba[i100 + c] * w100 +
              rasSoftRgba[i101 + c] * w101 +
              rasSoftRgba[i110 + c] * w110 +
              rasSoftRgba[i111 + c] * w111;
            out[outOff + c] = val <= 0 ? 0 : val >= 255 ? 255 : Math.round(val);
          }
        }

        outOff += 4;
        fx += dFx_dx;
        fy += dFy_dx;
        fz += dFz_dx;
      }
    }
  }

  return { softPosteriors: smoothSoftPosteriorsRgba8(out, softDims), softDims };
}

/**
 * Fast 1-pass separable 3-tap [0.25, 0.5, 0.25] smoothing kernel on the downsampled
 * RGBA8 soft posterior grid (~128^3, <8 ms) to eliminate 3 mm nnU-Net stair-stepping.
 */
function smoothSoftPosteriorsRgba8(src: Uint8Array, dims: Vec3): Uint8Array {
  const [nx, ny, nz] = dims;
  const total = nx * ny * nz * 4;
  const tmpA = new Uint8Array(total);
  const tmpB = new Uint8Array(total);
  const strideY = nx * 4;
  const strideZ = nx * ny * 4;

  // Pass 1: X axis
  for (let z = 0; z < nz; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < ny; y++) {
      const rowOff = zOff + y * strideY;
      for (let x = 0; x < nx; x++) {
        const xm = (x > 0 ? x - 1 : 0) * 4 + rowOff;
        const x0 = x * 4 + rowOff;
        const xp = (x + 1 < nx ? x + 1 : nx - 1) * 4 + rowOff;
        for (let c = 0; c < 4; c++) {
          tmpA[x0 + c] = (src[xm + c] + (src[x0 + c] << 1) + src[xp + c] + 2) >> 2;
        }
      }
    }
  }

  // Pass 2: Y axis
  for (let z = 0; z < nz; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < ny; y++) {
      const ym = zOff + (y > 0 ? y - 1 : 0) * strideY;
      const y0 = zOff + y * strideY;
      const yp = zOff + (y + 1 < ny ? y + 1 : ny - 1) * strideY;
      for (let i = 0; i < strideY; i++) {
        tmpB[y0 + i] = (tmpA[ym + i] + (tmpA[y0 + i] << 1) + tmpA[yp + i] + 2) >> 2;
      }
    }
  }

  // Pass 3: Z axis (write back into tmpA)
  for (let z = 0; z < nz; z++) {
    const zm = (z > 0 ? z - 1 : 0) * strideZ;
    const z0 = z * strideZ;
    const zp = (z + 1 < nz ? z + 1 : nz - 1) * strideZ;
    for (let i = 0; i < strideZ; i++) {
      tmpA[z0 + i] = (tmpB[zm + i] + (tmpB[z0 + i] << 1) + tmpB[zp + i] + 2) >> 2;
    }
  }

  return tmpA;
}

/**
 * 100% In-Browser WebGPU ONNX TotalSegmentator v2 (3 mm, 117-class nnU-Net) CT Engine.
 * Selects 33 high-value clinical organs via `secili`, groups them into 16 clean anatomical
 * compartments, supports automatic sliding-window tiling for full-body scans, and outputs
 * both exact native-resolution labels and continuous 4-channel RGBA8UNORM soft posteriors.
 */
export async function segmentCtTotalSegmentator(
  ctVolume: VolumeData,
  onProgress?: TotalSegProgressCallback,
): Promise<TotalSegCtResult> {
  const t0 = performance.now();

  onProgress?.('Loading ONNX Runtime WebGPU engine...', 1);
  const ort = await loadOrtWebGpu();
  const session = await getOrCreateSession(ort, onProgress);

  onProgress?.('Preparing 3.0 mm RAS CT grid & sliding-window tiles...', 28);
  await yieldFrame();

  const ras = buildRasGridSpec(ctVolume);
  const zStarts = computeTileStarts(ras.gridZ, PATCH_Z);
  const yStarts = computeTileStarts(ras.gridY, PATCH_Y);
  const xStarts = computeTileStarts(ras.gridX, PATCH_X);
  const totalTiles = zStarts.length * yStarts.length * xStarts.length;

  const { secili, diger } = buildSeciliAndDigerArrays();
  const seciliTensor = new ort.Tensor('int64', secili, [secili.length]);
  const digerTensor = new ort.Tensor('int64', diger, [diger.length]);
  const numSecili = SECILI_IDS.length;

  const patchInput = new Float32Array(PATCH_VOXELS);

  let rasLabels: Uint8Array;
  let rasSoftPost: Uint8Array;

  try {
    if (totalTiles === 1) {
      onProgress?.('Resampling CT into 3.0 mm RAS patch (112×112×128)...', 34);
      await yieldFrame();

      sampleRasPatchNormalized(ctVolume, ras, 0, 0, 0, patchInput);
      const inputTensor = new ort.Tensor('float32', patchInput, [
        1,
        1,
        PATCH_Z,
        PATCH_Y,
        PATCH_X,
      ]);

      onProgress?.(
        `Running TotalSegmentator 3 mm neural inference (${cachedSessionProvider.toUpperCase()})...`,
        48,
      );
      await yieldFrame();

      const outputs = await session.run({
        input: inputTensor,
        secili: seciliTensor,
        diger: digerTensor,
      });

      const olasilikTensor = outputs['olasilik'];
      if (!olasilikTensor) {
        throw new Error('TotalSegmentator ONNX output tensor "olasilik" was missing');
      }

      onProgress?.('Decoding 33 organ posteriors into 16 clinical groups...', 80);
      const olasilikRaw = await olasilikTensor.getData(true);
      const olasilik =
        olasilikRaw instanceof Float32Array
          ? olasilikRaw
          : new Float32Array(olasilikRaw as ArrayLike<number>);

      inputTensor.dispose?.();
      olasilikTensor.dispose?.();

      const decoded = decodeSingleTileOlasilik(olasilik, numSecili);
      rasLabels = decoded.rasLabels;
      rasSoftPost = decoded.rasSoftPost;
    } else {
      // Multi-tile overlapping sliding-window accumulation for large chest/abdomen/whole-body CTs.
      const totalRasVoxels = ras.gridZ * ras.gridY * ras.gridX;
      const numAccChannels = NUM_GROUPS + 1; // channel 0 = max(bg, other), channels 1..16 = clinical groups
      const accProbs = new Uint16Array(numAccChannels * totalRasVoxels);
      const accWeights = new Float32Array(totalRasVoxels);

      const winZ = makeCosineWindow1D(PATCH_Z);
      const winY = makeCosineWindow1D(PATCH_Y);
      const winX = makeCosineWindow1D(PATCH_X);
      const rasStrideY = ras.gridX;
      const rasStrideZ = ras.gridY * ras.gridX;

      const bgOffset = numSecili * PATCH_VOXELS;
      const otherOffset = (numSecili + 1) * PATCH_VOXELS;
      const groupProbs = new Float32Array(NUM_GROUPS + 1);

      let tileIdx = 0;
      for (const zs of zStarts) {
        for (const ys of yStarts) {
          for (const xs of xStarts) {
            tileIdx++;
            const pctStart = Math.round(30 + ((tileIdx - 1) / totalTiles) * 52);
            onProgress?.(
              `Running TotalSegmentator 3 mm tile ${tileIdx}/${totalTiles} (${cachedSessionProvider.toUpperCase()})...`,
              pctStart,
            );
            await yieldFrame();

            sampleRasPatchNormalized(ctVolume, ras, zs, ys, xs, patchInput);
            const inputTensor = new ort.Tensor('float32', patchInput, [
              1,
              1,
              PATCH_Z,
              PATCH_Y,
              PATCH_X,
            ]);

            const outputs = await session.run({
              input: inputTensor,
              secili: seciliTensor,
              diger: digerTensor,
            });
            const olasilikTensor = outputs['olasilik'];
            if (!olasilikTensor) {
              throw new Error('TotalSegmentator ONNX output tensor "olasilik" was missing');
            }
            const olasilikRaw = await olasilikTensor.getData(true);
            const olasilik =
              olasilikRaw instanceof Float32Array
                ? olasilikRaw
                : new Float32Array(olasilikRaw as ArrayLike<number>);

            inputTensor.dispose?.();
            olasilikTensor.dispose?.();

            let pv = 0;
            for (let pz = 0; pz < PATCH_Z; pz++) {
              const wz = winZ[pz];
              const gzOff = (zs + pz) * rasStrideZ;
              for (let py = 0; py < PATCH_Y; py++) {
                const wzy = wz * winY[py];
                const gzyOff = gzOff + (ys + py) * rasStrideY + xs;
                for (let px = 0; px < PATCH_X; px++) {
                  const w = wzy * winX[px];
                  const gv = gzyOff + px;
                  accWeights[gv] += w;

                  groupProbs.fill(0);
                  for (let s = 0; s < numSecili; s++) {
                    groupProbs[SECILI_TO_GROUP[s]] += olasilik[s * PATCH_VOXELS + pv];
                  }

                  const pBg = olasilik[bgOffset + pv];
                  const pOther = olasilik[otherOffset + pv];
                  const pReject = pBg > pOther ? pBg : pOther;

                  const scale = w * 4096.0;
                  const rejectAdd = Math.round(pReject * scale);
                  const curRej = accProbs[gv] + rejectAdd;
                  accProbs[gv] = curRej > 65535 ? 65535 : curRej;

                  for (let g = 1; g <= NUM_GROUPS; g++) {
                    const add = Math.round(groupProbs[g] * scale);
                    if (add > 0) {
                      const idx = g * totalRasVoxels + gv;
                      const sum = accProbs[idx] + add;
                      accProbs[idx] = sum > 65535 ? 65535 : sum;
                    }
                  }

                  pv++;
                }
              }
            }
          }
        }
      }

      onProgress?.('Blending sliding-window organ posteriors...', 84);
      await yieldFrame();

      rasLabels = new Uint8Array(totalRasVoxels);
      rasSoftPost = new Uint8Array(totalRasVoxels * 4);

      for (let v = 0; v < totalRasVoxels; v++) {
        const wSum = accWeights[v];
        if (wSum <= 1e-6) continue;
        const invScale = 1.0 / (wSum * 4096.0);

        const rejectProb = accProbs[v] * invScale;
        let bestGroup = 0;
        let bestProb = rejectProb;
        let sR = 0;
        let sG = 0;
        let sB = 0;
        let sA = 0;

        for (let g = 1; g <= NUM_GROUPS; g++) {
          const pg = accProbs[g * totalRasVoxels + v] * invScale;
          if (pg > bestProb) {
            bestProb = pg;
            bestGroup = g;
          }
          const ch = GROUP_TO_SOFT_CHAN[g];
          if (ch === 0) sR += pg;
          else if (ch === 1) sG += pg;
          else if (ch === 2) sB += pg;
          else if (ch === 3) sA += pg;
        }

        if (bestGroup > 0 && bestProb >= 0.15) {
          rasLabels[v] = bestGroup;
        }

        const off = v * 4;
        rasSoftPost[off] = clampByte(sR);
        rasSoftPost[off + 1] = clampByte(sG);
        rasSoftPost[off + 2] = clampByte(sB);
        rasSoftPost[off + 3] = clampByte(sA);
      }
    }
  } finally {
    seciliTensor.dispose?.();
    digerTensor.dispose?.();
  }

  onProgress?.('Resampling 16 CT organs & soft posteriors to native CT space...', 91);
  await yieldFrame();

  const { labels, organsDetected } = resampleRasLabelsToNativeGrid(rasLabels, ras, ctVolume);
  const { softPosteriors, softDims } = resampleRasSoftPostToNativeGrid(rasSoftPost, ras, ctVolume);

  const elapsedMs = Math.round(performance.now() - t0);
  onProgress?.(
    `TotalSegmentator 3 mm detected ${organsDetected} organ groups in ${(elapsedMs / 1000).toFixed(2)}s`,
    100,
  );

  const segVolume: VolumeData = {
    id: `seg-totalseg-${ctVolume.id}-${Date.now()}`,
    label: 'TotalSegmentator 3 mm (16 Organ Groups)',
    modality: 'SEG',
    studyInstanceUID: ctVolume.studyInstanceUID,
    seriesInstanceUID: `${ctVolume.seriesInstanceUID}.totalseg3mm`,
    studyDate: ctVolume.studyDate,
    patientName: ctVolume.patientName,
    patientId: ctVolume.patientId,
    geometry: ctVolume.geometry,
    scalars: labels,
    scalarMin: 0,
    scalarMax: NUM_GROUPS,
    defaultWindowCenter: NUM_GROUPS * 0.5,
    defaultWindowWidth: NUM_GROUPS,
    segmentLabels: TOTALSEG_CT_LABELS.map((l) => ({
      id: l.id,
      name: l.name,
      color: [...l.color] as [number, number, number],
      opacity: l.opacity,
      visible: l.visible,
    })),
    sliceCount: ctVolume.geometry.dimensions[2],
    loadTimeMs: elapsedMs,
    transferSyntaxSummary: `WebGPU TotalSegmentator 3 mm ONNX (${cachedSessionProvider.toUpperCase()})`,
  };

  return {
    segVolume,
    softPosteriors,
    softDims,
    stats: {
      elapsedMs,
      organsDetected,
    },
  };
}
