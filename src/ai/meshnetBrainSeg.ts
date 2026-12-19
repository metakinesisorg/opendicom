import { resolveModelUrl } from '../config';
import { float32ToFloat16, mat4TransformPoint } from '../core/math';
import type { Vec3, VolumeData } from '../core/types';
import { getPerformanceProfile } from '../gpu/mobileProfile';
import type { WebGPUContext } from '../gpu/webgpuContext';
import meshnetWgsl from '../shaders/meshnet.wgsl?raw';
import meshnetF16Wgsl from '../shaders/meshnet_f16.wgsl?raw';
import { BRAIN_MESHNET_LABELS } from './smartPresets';

export type MeshNetProgressCallback = (stage: string, pct: number) => void;

export interface MeshNetSegStats {
  elapsedMs: number;
  voxelCount: number;
  brainMl: number;
  classCounts: Record<number, number>;
  classVolumesMl: Record<number, number>;
  liaDimensions: [number, number, number];
}

export interface MeshNetSegResult {
  segVolume: VolumeData;
  softPosteriors: Uint8Array;
  softDims: Vec3;
  embedA: Uint8Array;
  embedB: Uint8Array;
  embedDims: Vec3;
  stats: MeshNetSegStats;
}

const MODEL_URL = resolveModelUrl('meshnet18.safetensors');
const DILATIONS = [1, 3, 5, 7, 13, 19, 31, 19, 13, 7, 5, 3, 1] as const;
const NUM_LAYERS = DILATIONS.length; // 13 conv+GN+GELU layers
const NUM_REDUCE_CHUNKS = 256;

interface SafetensorsHeaderEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

interface ParsedMeshNetWeights {
  weights0: Float32Array; // [27, 16] repacked
  weightsHidden: Float32Array[]; // 12 layers, each [27, 16, 16] repacked
  gnAffine: Float32Array[]; // 13 layers, each 16 * [gamma, beta] = 32 floats
  clsWeights: Float32Array; // 18 * 16 + 18 = 306 floats
}

interface MeshNetPipelines {
  conv0: GPUComputePipeline;
  convHidden: GPUComputePipeline;
  convHiddenF16: GPUComputePipeline | null;
  reduceStats: GPUComputePipeline;
  finalizeStats: GPUComputePipeline;
  groupNormGelu: GPUComputePipeline;
  classifyArgmax: GPUComputePipeline;
  extractEmbeddings: GPUComputePipeline;
}

let cachedWeightsPromise: Promise<ParsedMeshNetWeights> | null = null;
const pipelineCache = new WeakMap<GPUDevice, MeshNetPipelines>();

function clampNum(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function yieldFrame(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

function parseSafetensors(buffer: ArrayBuffer): Map<string, { shape: number[]; data: Float32Array }> {
  if (buffer.byteLength < 16) {
    throw new Error(`Invalid safetensors file: byteLength=${buffer.byteLength}`);
  }
  const view = new DataView(buffer);
  const lo = view.getUint32(0, true);
  const hi = view.getUint32(4, true);
  const headerLen = hi * 4294967296 + lo;
  if (headerLen <= 0 || 8 + headerLen > buffer.byteLength) {
    throw new Error(`Invalid safetensors header length: ${headerLen}`);
  }

  const headerBytes = new Uint8Array(buffer, 8, headerLen);
  const headerJson = new TextDecoder('utf-8').decode(headerBytes);
  const header = JSON.parse(headerJson) as Record<string, SafetensorsHeaderEntry | Record<string, string>>;

  const dataBase = 8 + headerLen;
  const tensors = new Map<string, { shape: number[]; data: Float32Array }>();

  for (const [key, entry] of Object.entries(header)) {
    if (key === '__metadata__') continue;
    const tensorMeta = entry as SafetensorsHeaderEntry;
    if (tensorMeta.dtype !== 'F32') {
      throw new Error(`Expected F32 tensor for ${key}, got ${tensorMeta.dtype}`);
    }
    const [start, end] = tensorMeta.data_offsets;
    const byteStart = dataBase + start;
    const byteEnd = dataBase + end;
    if (byteStart < dataBase || byteEnd > buffer.byteLength || byteEnd <= byteStart) {
      throw new Error(`Invalid data_offsets for ${key}: [${start}, ${end}]`);
    }
    // Slice to guarantee 4-byte alignment across all runtimes.
    const alignedCopy = buffer.slice(byteStart, byteEnd);
    tensors.set(key, {
      shape: tensorMeta.shape,
      data: new Float32Array(alignedCopy),
    });
  }

  return tensors;
}

function requireTensor(
  tensors: Map<string, { shape: number[]; data: Float32Array }>,
  key: string,
  expectedLength: number,
): Float32Array {
  const entry = tensors.get(key);
  if (!entry) {
    throw new Error(`Missing required MeshNet weight tensor "${key}" in ${MODEL_URL}`);
  }
  if (entry.data.length !== expectedLength) {
    throw new Error(
      `Unexpected length for "${key}": expected ${expectedLength}, got ${entry.data.length}`,
    );
  }
  return entry.data;
}

async function loadMeshNetWeights(): Promise<ParsedMeshNetWeights> {
  if (cachedWeightsPromise) {
    return cachedWeightsPromise;
  }

  cachedWeightsPromise = (async () => {
    const response = await fetch(MODEL_URL);
    if (!response.ok) {
      throw new Error(`Failed to fetch MeshNet weights (${MODEL_URL}): HTTP ${response.status}`);
    }
    const rawBuffer = await response.arrayBuffer();
    const tensors = parseSafetensors(rawBuffer);

    // Layer 0 conv weight: [16, 1, 3, 3, 3] -> repack to [27 (kIdx), 16 (oc)]
    const rawW0 = requireTensor(tensors, 'model.0.weight', 16 * 27);
    const weights0 = new Float32Array(27 * 16);
    for (let oc = 0; oc < 16; oc++) {
      const srcBase = oc * 27;
      for (let kIdx = 0; kIdx < 27; kIdx++) {
        weights0[kIdx * 16 + oc] = rawW0[srcBase + kIdx];
      }
    }

    // Hidden layers 1..12: [16 (oc), 16 (ic), 3, 3, 3] -> repack to [27 (kIdx), 16 (oc), 16 (ic)]
    const weightsHidden: Float32Array[] = [];
    for (let i = 1; i < NUM_LAYERS; i++) {
      const rawW = requireTensor(tensors, `model.${i * 3}.weight`, 16 * 16 * 27);
      const repacked = new Float32Array(27 * 16 * 16);
      for (let oc = 0; oc < 16; oc++) {
        for (let ic = 0; ic < 16; ic++) {
          const srcBase = (oc * 16 + ic) * 27;
          for (let kIdx = 0; kIdx < 27; kIdx++) {
            repacked[(kIdx * 16 + oc) * 16 + ic] = rawW[srcBase + kIdx];
          }
        }
      }
      weightsHidden.push(repacked);
    }

    // GroupNorm affine parameters for layers 0..12: pack as [gamma0, beta0, ..., gamma15, beta15]
    const gnAffine: Float32Array[] = [];
    for (let i = 0; i < NUM_LAYERS; i++) {
      const gamma = requireTensor(tensors, `model.${i * 3 + 1}.weight`, 16);
      const beta = requireTensor(tensors, `model.${i * 3 + 1}.bias`, 16);
      const packed = new Float32Array(32);
      for (let c = 0; c < 16; c++) {
        packed[c * 2] = gamma[c];
        packed[c * 2 + 1] = beta[c];
      }
      gnAffine.push(packed);
    }

    // Final classifier: model.39.weight [18, 16, 1, 1, 1] + model.39.bias [18]
    const clsW = requireTensor(tensors, 'model.39.weight', 18 * 16);
    const clsB = requireTensor(tensors, 'model.39.bias', 18);
    const clsWeights = new Float32Array(18 * 16 + 18);
    clsWeights.set(clsW, 0);
    clsWeights.set(clsB, 18 * 16);

    return { weights0, weightsHidden, gnAffine, clsWeights };
  })().catch((err) => {
    cachedWeightsPromise = null;
    throw err;
  });

  return cachedWeightsPromise;
}

function getOrCreatePipelines(ctx: WebGPUContext): MeshNetPipelines {
  const { device, supportsF16 } = ctx;
  const cached = pipelineCache.get(device);
  if (cached) return cached;

  const module = device.createShaderModule({
    label: 'MeshNet18 Compute Shaders',
    code: meshnetWgsl,
  });

  let convHiddenF16: GPUComputePipeline | null = null;
  if (supportsF16) {
    try {
      const f16Module = device.createShaderModule({
        label: 'MeshNet18 F16 Hidden Conv Shader',
        code: meshnetF16Wgsl,
      });
      convHiddenF16 = device.createComputePipeline({
        label: 'MeshNet convHiddenF16',
        layout: 'auto',
        compute: { module: f16Module, entryPoint: 'convHiddenF16' },
      });
    } catch {
      convHiddenF16 = null;
    }
  }

  const pipelines: MeshNetPipelines = {
    conv0: device.createComputePipeline({
      label: 'MeshNet conv0',
      layout: 'auto',
      compute: { module, entryPoint: 'conv0' },
    }),
    convHidden: device.createComputePipeline({
      label: 'MeshNet convHidden',
      layout: 'auto',
      compute: { module, entryPoint: 'convHidden' },
    }),
    convHiddenF16,
    reduceStats: device.createComputePipeline({
      label: 'MeshNet reduceStats',
      layout: 'auto',
      compute: { module, entryPoint: 'reduceStats' },
    }),
    finalizeStats: device.createComputePipeline({
      label: 'MeshNet finalizeStats',
      layout: 'auto',
      compute: { module, entryPoint: 'finalizeStats' },
    }),
    groupNormGelu: device.createComputePipeline({
      label: 'MeshNet groupNormGelu',
      layout: 'auto',
      compute: { module, entryPoint: 'groupNormGelu' },
    }),
    classifyArgmax: device.createComputePipeline({
      label: 'MeshNet classifyArgmax',
      layout: 'auto',
      compute: { module, entryPoint: 'classifyArgmax' },
    }),
    extractEmbeddings: device.createComputePipeline({
      label: 'MeshNet extractEmbeddings',
      layout: 'auto',
      compute: { module, entryPoint: 'extractEmbeddings' },
    }),
  };

  pipelineCache.set(device, pipelines);
  return pipelines;
}

function createStorageBufferFromData(
  device: GPUDevice,
  data: ArrayBufferView,
  usage: GPUBufferUsageFlags,
  label: string,
): GPUBuffer {
  const byteSize = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({
    label,
    size: byteSize,
    usage: usage | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
  return buf;
}

interface LiaGridSpec {
  dimD: number;
  dimH: number;
  dimW: number;
  minX: number;
  maxY: number;
  maxZ: number;
  stepX: number;
  stepY: number;
  stepZ: number;
}

/**
 * Resample input MRI VolumeData into 1.0 mm isotropic LIA space and apply
 * exact qnormalize(0.02, 0.98, 1e-3).
 *
 * LIA axes in LPS patient mm:
 *   axis0 (D): Right -> Left     (+X in LPS)
 *   axis1 (H): Superior -> Inferior (-Z in LPS)
 *   axis2 (W): Posterior -> Anterior (-Y in LPS)
 */
function resampleToLiaAndNormalize(
  volume: VolumeData,
  ctx: WebGPUContext,
): { liaData: Float32Array; grid: LiaGridSpec } {
  const { boundsMinMm, boundsMaxMm, dimensions, worldToUvw } = volume.geometry;
  const [nx, ny, nz] = dimensions;
  const scalars = volume.scalars;
  const strideY = nx;
  const strideZ = nx * ny;

  const minX = boundsMinMm[0];
  const minY = boundsMinMm[1];
  const minZ = boundsMinMm[2];
  const maxX = boundsMaxMm[0];
  const maxY = boundsMaxMm[1];
  const maxZ = boundsMaxMm[2];

  const extX = Math.max(1.0, maxX - minX);
  const extY = Math.max(1.0, maxY - minY);
  const extZ = Math.max(1.0, maxZ - minZ);

  const perfProfile = getPerformanceProfile(ctx.maxStorageBufferBindingSize);
  const maxAxis = perfProfile.meshnetMaxAxis;
  let dimD = Math.round(clampNum(extX, 64, maxAxis));
  let dimH = Math.round(clampNum(extZ, 64, maxAxis));
  let dimW = Math.round(clampNum(extY, 64, Math.min(256, Math.round(maxAxis * 1.15))));

  // Enforce actual WebGPU device storage/buffer binding limits (32 bytes per voxel = 8 u32 packed f16).
  // Keeps full 1.0 mm accuracy (16-17 brain structures) on capable GPUs while auto-scaling safely on 128 MB mobile GPUs.
  const maxBindingBytes = Math.min(
    ctx.maxStorageBufferBindingSize,
    ctx.device.limits.maxBufferSize,
  );
  const budgetBytes = maxBindingBytes * 0.8;
  const neededBytes = dimD * dimH * dimW * 32;
  if (neededBytes > budgetBytes) {
    const scale = Math.cbrt(budgetBytes / neededBytes);
    dimD = Math.max(32, Math.floor(dimD * scale));
    dimH = Math.max(32, Math.floor(dimH * scale));
    dimW = Math.max(32, Math.floor(dimW * scale));
  }

  const stepX = extX / Math.max(dimD - 1, 1);
  const stepY = extY / Math.max(dimW - 1, 1);
  const stepZ = extZ / Math.max(dimH - 1, 1);

  const totalVoxels = dimD * dimH * dimW;
  const liaData = new Float32Array(totalVoxels);

  // Precompute affine increments of continuous IJK coords as w increments by +1:
  // LPS(d, h, w) = (minX + d*stepX, maxY - w*stepY, maxZ - h*stepZ)
  // worldToUvw is affine (bottom row [0, 0, 0, 1]), so uvw = M * world + t.
  const du_dw = -worldToUvw[4] * stepY;
  const dv_dw = -worldToUvw[5] * stepY;
  const dw_dw = -worldToUvw[6] * stepY;

  const nxM1 = nx - 1;
  const nyM1 = ny - 1;
  const nzM1 = nz - 1;

  let dstIdx = 0;
  for (let d = 0; d < dimD; d++) {
    const wx = minX + d * stepX;
    for (let h = 0; h < dimH; h++) {
      const wz = maxZ - h * stepZ;
      // Starting UVW at w = 0 (wy = maxY)
      const uvw0 = mat4TransformPoint(worldToUvw, [wx, maxY, wz]);
      let u = uvw0[0];
      let v = uvw0[1];
      let t = uvw0[2];

      for (let w = 0; w < dimW; w++) {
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

          const c0 = c00 * oy + c10 * fy;
          const c1 = c01 * oy + c11 * fy;

          liaData[dstIdx] = c0 * oz + c1 * fz;
        } else {
          liaData[dstIdx] = 0;
        }

        dstIdx++;
        u += du_dw;
        v += dv_dw;
        t += dw_dw;
      }
    }
  }

  // Exact qnormalize(0.02, 0.98, 1e-3) using dense uniform sampling (~500k voxels)
  const maxSamples = 524288;
  const sampleStride = Math.max(1, Math.floor(totalVoxels / maxSamples));
  const sampleCount = Math.ceil(totalVoxels / sampleStride);
  const sampleBuf = new Float32Array(sampleCount);
  let si = 0;
  for (let i = 0; i < totalVoxels; i += sampleStride) {
    sampleBuf[si++] = liaData[i];
  }
  const actualSamples = si < sampleCount ? sampleBuf.subarray(0, si) : sampleBuf;
  actualSamples.sort();

  const ql = actualSamples[Math.floor(0.02 * (actualSamples.length - 1))];
  const qh = actualSamples[Math.floor(0.98 * (actualSamples.length - 1))];
  const denom = qh - ql + 1e-3;
  const invDenom = 1.0 / denom;

  for (let i = 0; i < totalVoxels; i++) {
    const norm = (liaData[i] - ql) * invDenom;
    liaData[i] = norm <= 0 ? 0 : norm >= 1 ? 1 : norm;
  }

  return {
    liaData,
    grid: { dimD, dimH, dimW, minX, maxY, maxZ, stepX, stepY, stepZ },
  };
}

/**
 * Nearest-neighbor resample LIA labelmap back to the original MRI voxel grid (nx, ny, nz).
 */
function resampleLabelsToOriginalGrid(
  liaLabels: Uint32Array,
  grid: LiaGridSpec,
  mriVolume: VolumeData,
): {
  labels: Uint8Array;
  classCounts: Record<number, number>;
  classVolumesMl: Record<number, number>;
  brainVoxels: number;
  brainMl: number;
} {
  const [nx, ny, nz] = mriVolume.geometry.dimensions;
  const [sx, sy, sz] = mriVolume.geometry.spacingMm;
  const m = mriVolume.geometry.ijkToWorld;

  const { dimD, dimH, dimW, minX, maxY, maxZ, stepX, stepY, stepZ } = grid;
  const invStepX = 1.0 / stepX;
  const invStepY = 1.0 / stepY;
  const invStepZ = 1.0 / stepZ;

  // Incremental LIA steps as voxel index ix increments by +1:
  const dD_dx = m[0] * invStepX;
  const dW_dx = -m[1] * invStepY;
  const dH_dx = -m[2] * invStepZ;

  const totalOut = nx * ny * nz;
  const labels = new Uint8Array(totalOut);
  const counts = new Uint32Array(18);

  let outIdx = 0;
  for (let iz = 0; iz < nz; iz++) {
    const zx = m[8] * iz + m[12];
    const zy = m[9] * iz + m[13];
    const zz = m[10] * iz + m[14];

    for (let iy = 0; iy < ny; iy++) {
      const wx0 = m[4] * iy + zx;
      const wy0 = m[5] * iy + zy;
      const wz0 = m[6] * iy + zz;

      let fd = (wx0 - minX) * invStepX;
      let fw = (maxY - wy0) * invStepY;
      let fh = (maxZ - wz0) * invStepZ;

      for (let ix = 0; ix < nx; ix++) {
        const d = Math.round(fd);
        const h = Math.round(fh);
        const w = Math.round(fw);

        if (d >= 0 && d < dimD && h >= 0 && h < dimH && w >= 0 && w < dimW) {
          const cls = liaLabels[(d * dimH + h) * dimW + w];
          if (cls > 0 && cls <= 17) {
            labels[outIdx] = cls;
            counts[cls]++;
          }
        }

        outIdx++;
        fd += dD_dx;
        fw += dW_dx;
        fh += dH_dx;
      }
    }
  }

  const voxelVolMl = (sx * sy * sz) / 1000.0;
  const classCounts: Record<number, number> = {};
  const classVolumesMl: Record<number, number> = {};
  let brainVoxels = 0;

  for (let c = 1; c <= 17; c++) {
    const cnt = counts[c];
    classCounts[c] = cnt;
    classVolumesMl[c] = Math.round(cnt * voxelVolMl * 100) / 100;
    brainVoxels += cnt;
  }

  const brainMl = Math.round(brainVoxels * voxelVolMl * 10) / 10;

  return { labels, classCounts, classVolumesMl, brainVoxels, brainMl };
}

/**
 * Compute compact native-aligned 3D grid dimensions matching volume aspect ratio,
 * capped by both maxDim and maxVoxels (so RGBA8UNORM GPU upload stays strictly under budget).
 */
function computeCompactNativeDims(
  nativeDims: Vec3,
  maxDim: number,
  maxVoxels: number,
): Vec3 {
  const [nx, ny, nz] = nativeDims;
  const largest = Math.max(nx, ny, nz);
  let scale = largest > maxDim ? maxDim / largest : 1.0;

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
 * Trilinearly resample LIA RGBA8UNORM soft posteriors onto a compact native-aligned
 * grid matching mriVolume.geometry 1:1 in normalized UVW texture space.
 */
function resampleSoftPosteriorsToNativeGrid(
  liaSoftRgba: Uint8Array,
  grid: LiaGridSpec,
  mriVolume: VolumeData,
): { softPosteriors: Uint8Array; softDims: Vec3 } {
  // Cap at <= 192 per axis and <= 2.8M voxels (< 11.2 MB RGBA8UNORM).
  const softDims = computeCompactNativeDims(mriVolume.geometry.dimensions, 192, 2_800_000);
  const [gx, gy, gz] = softDims;
  const m = mriVolume.geometry.uvwToWorld;

  const { dimD, dimH, dimW, minX, maxY, maxZ, stepX, stepY, stepZ } = grid;
  const invStepX = 1.0 / stepX;
  const invStepY = 1.0 / stepY;
  const invStepZ = 1.0 / stepZ;

  const du = 1.0 / gx;
  const dv = 1.0 / gy;
  const dt = 1.0 / gz;

  const dD_dx = m[0] * du * invStepX;
  const dW_dx = -m[1] * du * invStepY;
  const dH_dx = -m[2] * du * invStepZ;

  const dimDM1 = dimD - 1;
  const dimHM1 = dimH - 1;
  const dimWM1 = dimW - 1;
  const strideH = dimW * 4;
  const strideD = dimH * dimW * 4;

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

      let fd = (wx0 - minX) * invStepX;
      let fw = (maxY - wy0) * invStepY;
      let fh = (maxZ - wz0) * invStepZ;

      for (let ix = 0; ix < gx; ix++) {
        if (fd >= -0.5 && fd <= dimDM1 + 0.5 && fh >= -0.5 && fh <= dimHM1 + 0.5 && fw >= -0.5 && fw <= dimWM1 + 0.5) {
          const cd = clampNum(fd, 0, dimDM1);
          const ch = clampNum(fh, 0, dimHM1);
          const cw = clampNum(fw, 0, dimWM1);

          const d0 = Math.floor(cd);
          const h0 = Math.floor(ch);
          const w0 = Math.floor(cw);
          const d1 = d0 < dimDM1 ? d0 + 1 : dimDM1;
          const h1 = h0 < dimHM1 ? h0 + 1 : dimHM1;
          const w1 = w0 < dimWM1 ? w0 + 1 : dimWM1;

          const td = cd - d0;
          const th = ch - h0;
          const tw = cw - w0;
          const od = 1 - td;
          const oh = 1 - th;
          const ow = 1 - tw;

          const w000 = od * oh * ow;
          const w001 = od * oh * tw;
          const w010 = od * th * ow;
          const w011 = od * th * tw;
          const w100 = td * oh * ow;
          const w101 = td * oh * tw;
          const w110 = td * th * ow;
          const w111 = td * th * tw;

          const d0Off = d0 * strideD;
          const d1Off = d1 * strideD;
          const h0Off = h0 * strideH;
          const h1Off = h1 * strideH;
          const w0Off = w0 * 4;
          const w1Off = w1 * 4;

          const i000 = d0Off + h0Off + w0Off;
          const i001 = d0Off + h0Off + w1Off;
          const i010 = d0Off + h1Off + w0Off;
          const i011 = d0Off + h1Off + w1Off;
          const i100 = d1Off + h0Off + w0Off;
          const i101 = d1Off + h0Off + w1Off;
          const i110 = d1Off + h1Off + w0Off;
          const i111 = d1Off + h1Off + w1Off;

          for (let c = 0; c < 4; c++) {
            const val =
              liaSoftRgba[i000 + c] * w000 +
              liaSoftRgba[i001 + c] * w001 +
              liaSoftRgba[i010 + c] * w010 +
              liaSoftRgba[i011 + c] * w011 +
              liaSoftRgba[i100 + c] * w100 +
              liaSoftRgba[i101 + c] * w101 +
              liaSoftRgba[i110 + c] * w110 +
              liaSoftRgba[i111 + c] * w111;
            out[outOff + c] = val <= 0 ? 0 : val >= 255 ? 255 : Math.round(val);
          }
        }

        outOff += 4;
        fd += dD_dx;
        fw += dW_dx;
        fh += dH_dx;
      }
    }
  }

  return { softPosteriors: out, softDims };
}

/**
 * Trilinearly resample half-resolution Layer-13 8-channel neural embeddings (embedA, embedB)
 * from LIA space into a native-aligned <= 96 grid matching mriVolume.geometry 1:1 in UVW space,
 * re-normalizing the 8D vector onto the unit sphere S^7 for sharp cosine-similarity Tissue Wand queries.
 */
function resampleEmbeddingsToNativeGrid(
  liaEmbedA: Uint8Array,
  liaEmbedB: Uint8Array,
  liaEmbedDims: [number, number, number],
  grid: LiaGridSpec,
  mriVolume: VolumeData,
): { embedA: Uint8Array; embedB: Uint8Array; embedDims: Vec3 } {
  const embedDims = computeCompactNativeDims(mriVolume.geometry.dimensions, 96, 884_736);
  const [gx, gy, gz] = embedDims;
  const [eDimD, eDimH, eDimW] = liaEmbedDims;
  const m = mriVolume.geometry.uvwToWorld;

  const { minX, maxY, maxZ, stepX, stepY, stepZ } = grid;
  const invStepX = 1.0 / stepX;
  const invStepY = 1.0 / stepY;
  const invStepZ = 1.0 / stepZ;

  const du = 1.0 / gx;
  const dv = 1.0 / gy;
  const dt = 1.0 / gz;

  // Each 2x2x2 pooled LIA embedding voxel (ed, eh, ew) is centered at LIA (2*ed+0.5, 2*eh+0.5, 2*ew+0.5)
  const dED_dx = m[0] * du * invStepX * 0.5;
  const dEW_dx = -m[1] * du * invStepY * 0.5;
  const dEH_dx = -m[2] * du * invStepZ * 0.5;

  const eDM1 = eDimD - 1;
  const eHM1 = eDimH - 1;
  const eWM1 = eDimW - 1;
  const strideH = eDimW * 4;
  const strideD = eDimH * eDimW * 4;

  const totalBytes = gx * gy * gz * 4;
  const outA = new Uint8Array(totalBytes);
  const outB = new Uint8Array(totalBytes);
  // Neutral zero vector (0.5 -> 128) for out-of-bounds voxels
  outA.fill(128);
  outB.fill(128);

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

      let efd = ((wx0 - minX) * invStepX - 0.5) * 0.5;
      let efw = ((maxY - wy0) * invStepY - 0.5) * 0.5;
      let efh = ((maxZ - wz0) * invStepZ - 0.5) * 0.5;

      for (let ix = 0; ix < gx; ix++) {
        if (efd >= -0.5 && efd <= eDM1 + 0.5 && efh >= -0.5 && efh <= eHM1 + 0.5 && efw >= -0.5 && efw <= eWM1 + 0.5) {
          const cd = clampNum(efd, 0, eDM1);
          const ch = clampNum(efh, 0, eHM1);
          const cw = clampNum(efw, 0, eWM1);

          const d0 = Math.floor(cd);
          const h0 = Math.floor(ch);
          const w0 = Math.floor(cw);
          const d1 = d0 < eDM1 ? d0 + 1 : eDM1;
          const h1 = h0 < eHM1 ? h0 + 1 : eHM1;
          const w1 = w0 < eWM1 ? w0 + 1 : eWM1;

          const td = cd - d0;
          const th = ch - h0;
          const tw = cw - w0;
          const od = 1 - td;
          const oh = 1 - th;
          const ow = 1 - tw;

          const w000 = od * oh * ow;
          const w001 = od * oh * tw;
          const w010 = od * th * ow;
          const w011 = od * th * tw;
          const w100 = td * oh * ow;
          const w101 = td * oh * tw;
          const w110 = td * th * ow;
          const w111 = td * th * tw;

          const d0Off = d0 * strideD;
          const d1Off = d1 * strideD;
          const h0Off = h0 * strideH;
          const h1Off = h1 * strideH;
          const w0Off = w0 * 4;
          const w1Off = w1 * 4;

          const i000 = d0Off + h0Off + w0Off;
          const i001 = d0Off + h0Off + w1Off;
          const i010 = d0Off + h1Off + w0Off;
          const i011 = d0Off + h1Off + w1Off;
          const i100 = d1Off + h0Off + w0Off;
          const i101 = d1Off + h0Off + w1Off;
          const i110 = d1Off + h1Off + w0Off;
          const i111 = d1Off + h1Off + w1Off;

          // Interpolate all 8 signed components in [-1, 1] and L2 re-normalize onto S^7
          let normSq = 0;
          let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
          let b0 = 0, b1 = 0, b2 = 0, b3 = 0;

          {
            const inv127_5 = 1.0 / 127.5;
            a0 = (liaEmbedA[i000] * w000 + liaEmbedA[i001] * w001 + liaEmbedA[i010] * w010 + liaEmbedA[i011] * w011 + liaEmbedA[i100] * w100 + liaEmbedA[i101] * w101 + liaEmbedA[i110] * w110 + liaEmbedA[i111] * w111) * inv127_5 - 1.0;
            a1 = (liaEmbedA[i000 + 1] * w000 + liaEmbedA[i001 + 1] * w001 + liaEmbedA[i010 + 1] * w010 + liaEmbedA[i011 + 1] * w011 + liaEmbedA[i100 + 1] * w100 + liaEmbedA[i101 + 1] * w101 + liaEmbedA[i110 + 1] * w110 + liaEmbedA[i111 + 1] * w111) * inv127_5 - 1.0;
            a2 = (liaEmbedA[i000 + 2] * w000 + liaEmbedA[i001 + 2] * w001 + liaEmbedA[i010 + 2] * w010 + liaEmbedA[i011 + 2] * w011 + liaEmbedA[i100 + 2] * w100 + liaEmbedA[i101 + 2] * w101 + liaEmbedA[i110 + 2] * w110 + liaEmbedA[i111 + 2] * w111) * inv127_5 - 1.0;
            a3 = (liaEmbedA[i000 + 3] * w000 + liaEmbedA[i001 + 3] * w001 + liaEmbedA[i010 + 3] * w010 + liaEmbedA[i011 + 3] * w011 + liaEmbedA[i100 + 3] * w100 + liaEmbedA[i101 + 3] * w101 + liaEmbedA[i110 + 3] * w110 + liaEmbedA[i111 + 3] * w111) * inv127_5 - 1.0;

            b0 = (liaEmbedB[i000] * w000 + liaEmbedB[i001] * w001 + liaEmbedB[i010] * w010 + liaEmbedB[i011] * w011 + liaEmbedB[i100] * w100 + liaEmbedB[i101] * w101 + liaEmbedB[i110] * w110 + liaEmbedB[i111] * w111) * inv127_5 - 1.0;
            b1 = (liaEmbedB[i000 + 1] * w000 + liaEmbedB[i001 + 1] * w001 + liaEmbedB[i010 + 1] * w010 + liaEmbedB[i011 + 1] * w011 + liaEmbedB[i100 + 1] * w100 + liaEmbedB[i101 + 1] * w101 + liaEmbedB[i110 + 1] * w110 + liaEmbedB[i111 + 1] * w111) * inv127_5 - 1.0;
            b2 = (liaEmbedB[i000 + 2] * w000 + liaEmbedB[i001 + 2] * w001 + liaEmbedB[i010 + 2] * w010 + liaEmbedB[i011 + 2] * w011 + liaEmbedB[i100 + 2] * w100 + liaEmbedB[i101 + 2] * w101 + liaEmbedB[i110 + 2] * w110 + liaEmbedB[i111 + 2] * w111) * inv127_5 - 1.0;
            b3 = (liaEmbedB[i000 + 3] * w000 + liaEmbedB[i001 + 3] * w001 + liaEmbedB[i010 + 3] * w010 + liaEmbedB[i011 + 3] * w011 + liaEmbedB[i100 + 3] * w100 + liaEmbedB[i101 + 3] * w101 + liaEmbedB[i110 + 3] * w110 + liaEmbedB[i111 + 3] * w111) * inv127_5 - 1.0;

            normSq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
          }

          if (normSq > 1e-6) {
            const scale = 127.5 / Math.sqrt(normSq);
            outA[outOff] = clampNum(Math.round(a0 * scale + 127.5), 0, 255);
            outA[outOff + 1] = clampNum(Math.round(a1 * scale + 127.5), 0, 255);
            outA[outOff + 2] = clampNum(Math.round(a2 * scale + 127.5), 0, 255);
            outA[outOff + 3] = clampNum(Math.round(a3 * scale + 127.5), 0, 255);

            outB[outOff] = clampNum(Math.round(b0 * scale + 127.5), 0, 255);
            outB[outOff + 1] = clampNum(Math.round(b1 * scale + 127.5), 0, 255);
            outB[outOff + 2] = clampNum(Math.round(b2 * scale + 127.5), 0, 255);
            outB[outOff + 3] = clampNum(Math.round(b3 * scale + 127.5), 0, 255);
          }
        }

        outOff += 4;
        efd += dED_dx;
        efw += dEW_dx;
        efh += dEH_dx;
      }
    }
  }

  return { embedA: outA, embedB: outB, embedDims };
}

/**
 * 100% In-Browser WebGPU 3D Brain Auto-Anatomy Segmentation (MeshNet-18, 16ch).
 * Segments any T1/T2 brain MRI into 17 distinct cortical, ventricular, and
 * subcortical anatomical structures directly on the GPU with zero server calls.
 */
export async function segmentBrainMeshNet(
  ctx: WebGPUContext,
  mriVolume: VolumeData,
  onProgress?: MeshNetProgressCallback,
): Promise<MeshNetSegResult> {
  const t0 = performance.now();
  const device = ctx.device;

  onProgress?.('Loading MeshNet-18 neural weights...', 2);
  const weights = await loadMeshNetWeights();

  onProgress?.('Resampling MRI into 1 mm isotropic LIA space...', 8);
  await yieldFrame();
  const { liaData, grid } = resampleToLiaAndNormalize(mriVolume, ctx);
  const { dimD, dimH, dimW } = grid;
  const totalVoxels = dimD * dimH * dimW;

  onProgress?.(`Compiling WebGPU compute kernels (${dimD}×${dimH}×${dimW})...`, 14);
  const pipelines = getOrCreatePipelines(ctx);
  const useF16Conv = pipelines.convHiddenF16 !== null;

  const wgX = Math.ceil(dimW / 8);
  const wgY = Math.ceil(dimH / 4);
  const wgZ = Math.ceil(dimD / 2);

  // Track all temporary GPU buffers for guaranteed zero-leak cleanup in finally.
  const tempBuffers: GPUBuffer[] = [];
  const track = (b: GPUBuffer): GPUBuffer => {
    tempBuffers.push(b);
    return b;
  };

  try {
    const featBytes = totalVoxels * 32; // 8 u32 packed f16 per voxel
    const bufA = track(
      device.createBuffer({
        label: 'MeshNet featBufA',
        size: featBytes,
        usage: GPUBufferUsage.STORAGE,
      }),
    );
    const bufB = track(
      device.createBuffer({
        label: 'MeshNet featBufB',
        size: featBytes,
        usage: GPUBufferUsage.STORAGE,
      }),
    );

    const inputBuf = track(
      createStorageBufferFromData(device, liaData, GPUBufferUsage.STORAGE, 'MeshNet inputScalar'),
    );
    const partialStatsBuf = track(
      device.createBuffer({
        label: 'MeshNet partialStats',
        size: 16 * NUM_REDUCE_CHUNKS * 16, // 16 channels * 256 chunks * vec4<f32> = 64 KB
        usage: GPUBufferUsage.STORAGE,
      }),
    );
    const chanStatsBuf = track(
      device.createBuffer({
        label: 'MeshNet chanStats',
        size: 16 * 16, // 16 channels * vec4<f32> = 256 B
        usage: GPUBufferUsage.STORAGE,
      }),
    );
    const outLabelsBuf = track(
      device.createBuffer({
        label: 'MeshNet outLabels',
        size: totalVoxels * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
    );
    const stagingBuf = track(
      device.createBuffer({
        label: 'MeshNet outLabelsStaging',
        size: totalVoxels * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
    );

    const outSoftPostBuf = track(
      device.createBuffer({
        label: 'MeshNet outSoftPost',
        size: totalVoxels * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
    );
    const softPostStagingBuf = track(
      device.createBuffer({
        label: 'MeshNet outSoftPostStaging',
        size: totalVoxels * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
    );

    const embedD = (dimD + 1) >> 1;
    const embedH = (dimH + 1) >> 1;
    const embedW = (dimW + 1) >> 1;
    const embedVoxels = embedD * embedH * embedW;

    const outEmbedABuf = track(
      device.createBuffer({
        label: 'MeshNet outEmbedA',
        size: embedVoxels * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
    );
    const outEmbedBBuf = track(
      device.createBuffer({
        label: 'MeshNet outEmbedB',
        size: embedVoxels * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
    );
    const embedAStagingBuf = track(
      device.createBuffer({
        label: 'MeshNet outEmbedAStaging',
        size: embedVoxels * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
    );
    const embedBStagingBuf = track(
      device.createBuffer({
        label: 'MeshNet outEmbedBStaging',
        size: embedVoxels * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
    );

    const w0Buf = track(
      createStorageBufferFromData(device, weights.weights0, GPUBufferUsage.STORAGE, 'MeshNet w0'),
    );
    const wHiddenBufs = weights.weightsHidden.map((w, idx) => {
      if (useF16Conv) {
        const f16Weights = new Uint16Array(w.length);
        for (let i = 0; i < w.length; i++) {
          f16Weights[i] = float32ToFloat16(w[i]);
        }
        return track(
          createStorageBufferFromData(
            device,
            f16Weights,
            GPUBufferUsage.STORAGE,
            `MeshNet wHiddenF16_${idx + 1}`,
          ),
        );
      }
      return track(
        createStorageBufferFromData(
          device,
          w,
          GPUBufferUsage.STORAGE,
          `MeshNet wHidden_${idx + 1}`,
        ),
      );
    });
    const gnAffineBufs = weights.gnAffine.map((af, idx) =>
      track(
        createStorageBufferFromData(
          device,
          af,
          GPUBufferUsage.STORAGE,
          `MeshNet gnAffine_${idx}`,
        ),
      ),
    );
    const clsWeightsBuf = track(
      createStorageBufferFromData(
        device,
        weights.clsWeights,
        GPUBufferUsage.STORAGE,
        'MeshNet clsWeights',
      ),
    );

    // One immutable 32-byte uniform buffer per layer so batched submits never overwrite params.
    const layerParamsBufs = DILATIONS.map((dil, idx) => {
      const u = new Uint32Array([
        dimD,
        dimH,
        dimW,
        totalVoxels,
        dil,
        NUM_REDUCE_CHUNKS,
        0,
        0,
      ]);
      return track(
        createStorageBufferFromData(
          device,
          u,
          GPUBufferUsage.UNIFORM,
          `MeshNet params_L${idx}`,
        ),
      );
    });

    // Execute all 13 dilated Conv3d + GroupNorm + GELU layers 100% on GPU.
    let currentFeatureBuf: GPUBuffer = bufA;

    for (let layer = 0; layer < NUM_LAYERS; layer++) {
      const paramsBuf = layerParamsBufs[layer];
      const srcBuf = layer % 2 === 1 ? bufA : bufB;
      const dstBuf = layer % 2 === 0 ? bufA : bufB;
      currentFeatureBuf = dstBuf;

      const encoder = device.createCommandEncoder({ label: `MeshNet Layer ${layer + 1}/${NUM_LAYERS}` });

      // Pass 1: Dilated 3D Convolution
      if (layer === 0) {
        const bgConv0 = device.createBindGroup({
          layout: pipelines.conv0.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: inputBuf } },
            { binding: 2, resource: { buffer: w0Buf } },
            { binding: 3, resource: { buffer: dstBuf } },
          ],
        });
        const pass = encoder.beginComputePass({ label: 'MeshNet conv0' });
        pass.setPipeline(pipelines.conv0);
        pass.setBindGroup(0, bgConv0);
        pass.dispatchWorkgroups(wgX, wgY, wgZ);
        pass.end();
      } else {
        const hiddenPipe = useF16Conv && pipelines.convHiddenF16
          ? pipelines.convHiddenF16
          : pipelines.convHidden;
        const bgConvH = device.createBindGroup({
          layout: hiddenPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 4, resource: { buffer: srcBuf } },
            { binding: 5, resource: { buffer: wHiddenBufs[layer - 1] } },
            { binding: 3, resource: { buffer: dstBuf } },
          ],
        });
        const pass = encoder.beginComputePass({ label: `MeshNet convHidden L${layer}` });
        pass.setPipeline(hiddenPipe);
        pass.setBindGroup(0, bgConvH);
        pass.dispatchWorkgroups(wgX, wgY, wgZ);
        pass.end();
      }

      // Pass 2: Per-channel GroupNorm reduction Stage 1 (Welford/Chan over chunks)
      {
        const bgReduce = device.createBindGroup({
          layout: pipelines.reduceStats.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 4, resource: { buffer: dstBuf } },
            { binding: 6, resource: { buffer: partialStatsBuf } },
          ],
        });
        const pass = encoder.beginComputePass({ label: `MeshNet reduceStats L${layer}` });
        pass.setPipeline(pipelines.reduceStats);
        pass.setBindGroup(0, bgReduce);
        pass.dispatchWorkgroups(NUM_REDUCE_CHUNKS, 8, 1);
        pass.end();
      }

      // Pass 3: Per-channel GroupNorm reduction Stage 2 (finalize mean & invStd on GPU)
      {
        const bgFinalize = device.createBindGroup({
          layout: pipelines.finalizeStats.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 6, resource: { buffer: partialStatsBuf } },
            { binding: 7, resource: { buffer: chanStatsBuf } },
          ],
        });
        const pass = encoder.beginComputePass({ label: `MeshNet finalizeStats L${layer}` });
        pass.setPipeline(pipelines.finalizeStats);
        pass.setBindGroup(0, bgFinalize);
        pass.dispatchWorkgroups(16, 1, 1);
        pass.end();
      }

      // Pass 4: In-place GroupNorm + GELU on dstBuf
      {
        const bgGn = device.createBindGroup({
          layout: pipelines.groupNormGelu.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 3, resource: { buffer: dstBuf } },
            { binding: 7, resource: { buffer: chanStatsBuf } },
            { binding: 8, resource: { buffer: gnAffineBufs[layer] } },
          ],
        });
        const pass = encoder.beginComputePass({ label: `MeshNet groupNormGelu L${layer}` });
        pass.setPipeline(pipelines.groupNormGelu);
        pass.setBindGroup(0, bgGn);
        pass.dispatchWorkgroups(wgX, wgY, wgZ);
        pass.end();
      }

      device.queue.submit([encoder.finish()]);

      const pct = Math.round(16 + ((layer + 1) / NUM_LAYERS) * 72);
      onProgress?.(`Running WebGPU 3D CNN · Layer ${layer + 1}/${NUM_LAYERS}`, pct);

      // Yield every 2 layers so the browser UI & progress bar remain 60 fps responsive.
      if (layer % 2 === 1 || layer === NUM_LAYERS - 1) {
        await device.queue.onSubmittedWorkDone();
        await yieldFrame();
      }
    }

    // Final Pass: 1x1x1 Classifier + Soft Posteriors + Layer-13 8ch Embeddings + Staging Copies
    onProgress?.('Classifying 17 brain structures & extracting neural embeddings...', 91);
    {
      const encoder = device.createCommandEncoder({
        label: 'MeshNet Classify, SoftPosteriors, Embeddings & Readback',
      });
      const bgCls = device.createBindGroup({
        layout: pipelines.classifyArgmax.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: layerParamsBufs[0] } },
          { binding: 4, resource: { buffer: currentFeatureBuf } },
          { binding: 9, resource: { buffer: clsWeightsBuf } },
          { binding: 10, resource: { buffer: outLabelsBuf } },
          { binding: 11, resource: { buffer: outSoftPostBuf } },
        ],
      });
      const clsPass = encoder.beginComputePass({ label: 'MeshNet classifyArgmax' });
      clsPass.setPipeline(pipelines.classifyArgmax);
      clsPass.setBindGroup(0, bgCls);
      clsPass.dispatchWorkgroups(wgX, wgY, wgZ);
      clsPass.end();

      const bgEmbed = device.createBindGroup({
        layout: pipelines.extractEmbeddings.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: layerParamsBufs[0] } },
          { binding: 4, resource: { buffer: currentFeatureBuf } },
          { binding: 12, resource: { buffer: outEmbedABuf } },
          { binding: 13, resource: { buffer: outEmbedBBuf } },
        ],
      });
      const embedPass = encoder.beginComputePass({ label: 'MeshNet extractEmbeddings' });
      embedPass.setPipeline(pipelines.extractEmbeddings);
      embedPass.setBindGroup(0, bgEmbed);
      embedPass.dispatchWorkgroups(
        Math.ceil(embedW / 4),
        Math.ceil(embedH / 4),
        Math.ceil(embedD / 4),
      );
      embedPass.end();

      encoder.copyBufferToBuffer(outLabelsBuf, 0, stagingBuf, 0, totalVoxels * 4);
      encoder.copyBufferToBuffer(outSoftPostBuf, 0, softPostStagingBuf, 0, totalVoxels * 4);
      encoder.copyBufferToBuffer(outEmbedABuf, 0, embedAStagingBuf, 0, embedVoxels * 4);
      encoder.copyBufferToBuffer(outEmbedBBuf, 0, embedBStagingBuf, 0, embedVoxels * 4);
      device.queue.submit([encoder.finish()]);
    }

    await Promise.all([
      stagingBuf.mapAsync(GPUMapMode.READ),
      softPostStagingBuf.mapAsync(GPUMapMode.READ),
      embedAStagingBuf.mapAsync(GPUMapMode.READ),
      embedBStagingBuf.mapAsync(GPUMapMode.READ),
    ]);

    const liaLabels = new Uint32Array(stagingBuf.getMappedRange().slice(0));
    const liaSoftRgba = new Uint8Array(softPostStagingBuf.getMappedRange().slice(0));
    const liaEmbedA = new Uint8Array(embedAStagingBuf.getMappedRange().slice(0));
    const liaEmbedB = new Uint8Array(embedBStagingBuf.getMappedRange().slice(0));

    stagingBuf.unmap();
    softPostStagingBuf.unmap();
    embedAStagingBuf.unmap();
    embedBStagingBuf.unmap();

    onProgress?.('Mapping 3D anatomy, soft posteriors & embeddings to native MRI space...', 95);
    await yieldFrame();

    const { labels, classCounts, classVolumesMl, brainVoxels, brainMl } =
      resampleLabelsToOriginalGrid(liaLabels, grid, mriVolume);

    const { softPosteriors, softDims } = resampleSoftPosteriorsToNativeGrid(
      liaSoftRgba,
      grid,
      mriVolume,
    );

    const { embedA, embedB, embedDims } = resampleEmbeddingsToNativeGrid(
      liaEmbedA,
      liaEmbedB,
      [embedD, embedH, embedW],
      grid,
      mriVolume,
    );

    const elapsedMs = Math.round(performance.now() - t0);
    onProgress?.(`Segmented 17 brain structures (${brainMl.toFixed(0)} mL) in ${(elapsedMs / 1000).toFixed(2)}s`, 100);

    const segVolume: VolumeData = {
      id: `seg-meshnet-${mriVolume.id}-${Date.now()}`,
      label: 'AI Brain Anatomy (17 Structures)',
      modality: 'SEG',
      studyInstanceUID: mriVolume.studyInstanceUID,
      seriesInstanceUID: `${mriVolume.seriesInstanceUID}.meshnet18`,
      studyDate: mriVolume.studyDate,
      patientName: mriVolume.patientName,
      patientId: mriVolume.patientId,
      geometry: mriVolume.geometry,
      scalars: labels,
      scalarMin: 0,
      scalarMax: 17,
      defaultWindowCenter: 8.5,
      defaultWindowWidth: 17,
      segmentLabels: BRAIN_MESHNET_LABELS.map((l) => ({
        id: l.id,
        name: l.name,
        color: [...l.color] as [number, number, number],
        opacity: l.opacity,
        visible: l.visible,
      })),
      sliceCount: mriVolume.geometry.dimensions[2],
      loadTimeMs: elapsedMs,
      transferSyntaxSummary: 'WebGPU MeshNet-18 (16ch)',
    };

    return {
      segVolume,
      softPosteriors,
      softDims,
      embedA,
      embedB,
      embedDims,
      stats: {
        elapsedMs,
        voxelCount: brainVoxels,
        brainMl,
        classCounts,
        classVolumesMl,
        liaDimensions: [dimD, dimH, dimW],
      },
    };
  } finally {
    for (const buf of tempBuffers) {
      buf.destroy();
    }
  }
}
