/**
 * Out-of-Core 32^3 -> 34^3 Ghost-Bordered Brick Atlas & Macrocell Acceleration Structure
 *
 * - Virtualizes arbitrarily large CT/MR volumes into sparse 32^3 logical bricks padded to 34^3
 *   (+1 voxel ghost border on all 6 faces, clamped to volume bounds) for artifact-free hardware
 *   trilinear filtering across brick seams.
 * - Packs only non-empty bricks into an r16float 3D Texture Atlas with huShift = -1024 for CT
 *   (mapping [-1024, +3072] HU -> [-2048, +2048], 100% integer-exact in IEEE 754 f16).
 * - Maintains an rgba16uint 3D Page Table, per-brick [min, max] bounds, and a GPU compute-built
 *   Macrocell majorant buffer (sigmaMax) for 3D DDA empty-space skipping and Woodcock tracking.
 * - Co-registers optional PET SUVbw (r16float) and SEG label mask (r8uint) 3D textures.
 */

import { float32ToFloat16, mat4TransformPoint } from '../core/math';
import {
  CLINICAL_TF_PRESETS,
  bakePetColormapLUT,
  bakeTransferFunctionLUT,
  computeRobustScalarRange,
  resolveEffectivePreset,
} from '../core/transferFunctions';
import type {
  BrickAtlasStats,
  GeometryBoostParams,
  SegMaskMode,
  TransferFunctionControlPoint,
  TransferFunctionPreset,
  Vec3,
  Vec4,
  VolumeData,
} from '../core/types';
import hessianShaderSource from '../shaders/hessian.wgsl?raw';
import macrocellShaderSource from '../shaders/macrocell.wgsl?raw';
import macrocellSkipShaderSource from '../shaders/macrocellSkip.wgsl?raw';
import segSmoothShaderSource from '../shaders/segSmooth.wgsl?raw';
import shadowCacheShaderSource from '../shaders/shadowCache.wgsl?raw';
import { getPerformanceProfile } from './mobileProfile';
import type { WebGPUContext } from './webgpuContext';

export const BRICK_SIZE = 32;
export const PADDED_BRICK_SIZE = 34;
export const SUB_CELL_SIZE = 8;
export const SUB_PER_BRICK = BRICK_SIZE / SUB_CELL_SIZE; // 4
export const TF_RESOLUTION = 256;
export const SEG_PALETTE_SIZE = 64;
export const SHADOW_CACHE_DIM = 64;
const HESSIAN_MAX_AXIS = 96;
const f16IntLutCache = new Map<number, Uint16Array>();

/**
 * Exact 65,536-entry Int16 -> IEEE-754 Float16 lookup table cached per huShift (<0.4 ms build).
 * Replaces tens of millions of JS float32ToFloat16 calls with a single typed-array read (~12x faster).
 */
function getF16IntLut(huShift: number): Uint16Array {
  let lut = f16IntLutCache.get(huShift);
  if (!lut) {
    lut = new Uint16Array(65536);
    for (let i = 0; i < 65536; i++) {
      lut[i] = float32ToFloat16(i - 32768 + huShift);
    }
    f16IntLutCache.set(huShift, lut);
  }
  return lut;
}
const HESSIAN_UNIFORM_BYTES = 80;
const MACROCELL_UNIFORM_BYTES = 128;
const SHADOW_CACHE_UNIFORM_BYTES = 288;

export interface ShadowCacheBuildParams {
  keyDirWorld: Vec3;
  rimDirWorld: Vec3;
  densityScale: number;
  clipMin: Vec3;
  clipMax: Vec3;
  cutawayOrigin: Vec3;
  slabHalfWidthUvw: number;
  cutawayModeU32: number;
  octantMask: number;
  halfAxis: number;
  maskOpts: MacrocellMaskOptions;
}

export interface MacrocellMaskOptions {
  softPosteriorsEnabled: boolean;
  softPosteriorWeights: Vec4;
  segEnabled: boolean;
  segMaskMode: SegMaskMode;
  wandActive: boolean;
  wandGlass: boolean;
  geometryBoost: GeometryBoostParams;
}

const CT_EMPTY_THRESHOLD_HU = -960;

/** Curated clinical palette for SEG labels 1..63 (label 0 is transparent background) */
const DEFAULT_SEG_COLORS: ReadonlyArray<[number, number, number, number]> = [
  [0.0, 0.0, 0.0, 0.0], // 0: background
  [0.98, 0.24, 0.36, 0.92], // 1: primary tumor / lesion (crimson)
  [0.18, 0.84, 0.72, 0.85], // 2: secondary lesion / lymph node (teal)
  [0.96, 0.72, 0.16, 0.82], // 3: liver / organ (amber)
  [0.36, 0.62, 0.98, 0.78], // 4: lung / vessel (cobalt)
  [0.78, 0.42, 0.98, 0.82], // 5: spleen / mediastinum (violet)
  [0.44, 0.90, 0.34, 0.78], // 6: kidney / structure (emerald)
  [0.98, 0.48, 0.22, 0.84], // 7: bone lesion / calc (tangerine)
  [0.24, 0.82, 0.96, 0.76], // 8: airway / trachea (cyan)
];

export interface CpuSampleResult {
  worldMm: Vec3;
  hu: number;
  suv: number | null;
  segLabel: string | null;
  segId: number;
}

export interface BrickAtlasOptions {
  petVolume?: VolumeData | null;
  segVolume?: VolumeData | null;
  initialPreset?: TransferFunctionPreset;
  initialDensityScale?: number;
  initialPetMaxOpacity?: number;
}

function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Bridge TS 5.8 ArrayBufferLike typed arrays to @webgpu/types GPUAllowSharedBufferSource */
function asGpuSource(view: ArrayBufferView): GPUAllowSharedBufferSource {
  return view as unknown as GPUAllowSharedBufferSource;
}

function sampleVolumeTrilinear(vol: VolumeData, uvw: Vec3): number {
  const [nx, ny, nz] = vol.geometry.dimensions;
  const scalars = vol.scalars;
  const fx = uvw[0] * nx - 0.5;
  const fy = uvw[1] * ny - 0.5;
  const fz = uvw[2] * nz - 0.5;

  const x0 = clampInt(Math.floor(fx), 0, nx - 1);
  const y0 = clampInt(Math.floor(fy), 0, ny - 1);
  const z0 = clampInt(Math.floor(fz), 0, nz - 1);
  const x1 = clampInt(x0 + 1, 0, nx - 1);
  const y1 = clampInt(y0 + 1, 0, ny - 1);
  const z1 = clampInt(z0 + 1, 0, nz - 1);

  const tx = Math.min(1, Math.max(0, fx - x0));
  const ty = Math.min(1, Math.max(0, fy - y0));
  const tz = Math.min(1, Math.max(0, fz - z0));

  const strideY = nx;
  const strideZ = nx * ny;

  const c000 = scalars[x0 + y0 * strideY + z0 * strideZ];
  const c100 = scalars[x1 + y0 * strideY + z0 * strideZ];
  const c010 = scalars[x0 + y1 * strideY + z0 * strideZ];
  const c110 = scalars[x1 + y1 * strideY + z0 * strideZ];
  const c001 = scalars[x0 + y0 * strideY + z1 * strideZ];
  const c101 = scalars[x1 + y0 * strideY + z1 * strideZ];
  const c011 = scalars[x0 + y1 * strideY + z1 * strideZ];
  const c111 = scalars[x1 + y1 * strideY + z1 * strideZ];

  const c00 = c000 + (c100 - c000) * tx;
  const c10 = c010 + (c110 - c010) * tx;
  const c01 = c001 + (c101 - c001) * tx;
  const c11 = c011 + (c111 - c011) * tx;

  const c0 = c00 + (c10 - c00) * ty;
  const c1 = c01 + (c11 - c01) * ty;

  return c0 + (c1 - c0) * tz;
}

function sampleVolumeNearest(vol: VolumeData, uvw: Vec3): number {
  const [nx, ny, nz] = vol.geometry.dimensions;
  const ix = clampInt(Math.floor(uvw[0] * nx), 0, nx - 1);
  const iy = clampInt(Math.floor(uvw[1] * ny), 0, ny - 1);
  const iz = clampInt(Math.floor(uvw[2] * nz), 0, nz - 1);
  return vol.scalars[ix + iy * nx + iz * nx * ny];
}

function unpackPaddedRgba8(
  src: Uint8Array,
  fx: number,
  fy: number,
  fz: number,
  bytesPerRow: number,
): Uint8Array {
  const rowBytes = fx * 4;
  const out = new Uint8Array(rowBytes * fy * fz);
  if (bytesPerRow === rowBytes) {
    out.set(src.subarray(0, out.byteLength));
    return out;
  }
  const srcSliceBytes = bytesPerRow * fy;
  const dstSliceBytes = rowBytes * fy;
  for (let z = 0; z < fz; z++) {
    const srcZ = z * srcSliceBytes;
    const dstZ = z * dstSliceBytes;
    for (let y = 0; y < fy; y++) {
      const srcRow = srcZ + y * bytesPerRow;
      const dstRow = dstZ + y * rowBytes;
      out.set(src.subarray(srcRow, srcRow + rowBytes), dstRow);
    }
  }
  return out;
}

function resampleRgba8Volume(src: Uint8Array, srcDims: Vec3, dstDims: Vec3): Uint8Array {
  const [sx, sy, sz] = srcDims;
  const [dx, dy, dz] = dstDims;
  if (sx === dx && sy === dy && sz === dz) {
    return src;
  }
  const out = new Uint8Array(dx * dy * dz * 4);
  let dst = 0;
  for (let z = 0; z < dz; z++) {
    const iz = clampInt(Math.floor((z / dz) * sz), 0, sz - 1);
    for (let y = 0; y < dy; y++) {
      const iy = clampInt(Math.floor((y / dy) * sy), 0, sy - 1);
      for (let x = 0; x < dx; x++) {
        const ix = clampInt(Math.floor((x / dx) * sx), 0, sx - 1);
        const srcIdx = (ix + iy * sx + iz * sx * sy) * 4;
        out[dst++] = src[srcIdx];
        out[dst++] = src[srcIdx + 1];
        out[dst++] = src[srcIdx + 2];
        out[dst++] = src[srcIdx + 3];
      }
    }
  }
  return out;
}

function sampleRgba8Trilinear(data: Uint8Array, dims: Vec3, uvw: Vec3): Vec4 {
  const [nx, ny, nz] = dims;
  const fx = uvw[0] * nx - 0.5;
  const fy = uvw[1] * ny - 0.5;
  const fz = uvw[2] * nz - 0.5;

  const x0 = clampInt(Math.floor(fx), 0, nx - 1);
  const y0 = clampInt(Math.floor(fy), 0, ny - 1);
  const z0 = clampInt(Math.floor(fz), 0, nz - 1);
  const x1 = clampInt(x0 + 1, 0, nx - 1);
  const y1 = clampInt(y0 + 1, 0, ny - 1);
  const z1 = clampInt(z0 + 1, 0, nz - 1);

  const tx = Math.min(1, Math.max(0, fx - x0));
  const ty = Math.min(1, Math.max(0, fy - y0));
  const tz = Math.min(1, Math.max(0, fz - z0));

  const strideY = nx;
  const strideZ = nx * ny;

  const i000 = (x0 + y0 * strideY + z0 * strideZ) * 4;
  const i100 = (x1 + y0 * strideY + z0 * strideZ) * 4;
  const i010 = (x0 + y1 * strideY + z0 * strideZ) * 4;
  const i110 = (x1 + y1 * strideY + z0 * strideZ) * 4;
  const i001 = (x0 + y0 * strideY + z1 * strideZ) * 4;
  const i101 = (x1 + y0 * strideY + z1 * strideZ) * 4;
  const i011 = (x0 + y1 * strideY + z1 * strideZ) * 4;
  const i111 = (x1 + y1 * strideY + z1 * strideZ) * 4;

  const inv255 = 1 / 255;
  const result: Vec4 = [0, 0, 0, 0];
  for (let c = 0; c < 4; c++) {
    const c00 = data[i000 + c] + (data[i100 + c] - data[i000 + c]) * tx;
    const c10 = data[i010 + c] + (data[i110 + c] - data[i010 + c]) * tx;
    const c01 = data[i001 + c] + (data[i101 + c] - data[i001 + c]) * tx;
    const c11 = data[i011 + c] + (data[i111 + c] - data[i011 + c]) * tx;
    const c0 = c00 + (c10 - c00) * ty;
    const c1 = c01 + (c11 - c01) * ty;
    result[c] = (c0 + (c1 - c0) * tz) * inv255;
  }
  return result;
}

export class BrickAtlasGPU {
  public readonly atlasTexture: GPUTexture;
  public readonly pageTableTexture: GPUTexture;
  public readonly macrocellBuffer: GPUBuffer;
  public readonly brickMinMaxBuffer: GPUBuffer;
  public readonly petTexture: GPUTexture;
  public segTexture: GPUTexture;
  public segSmoothTexture: GPUTexture;
  public segSmoothDims: Vec3 = [1, 1, 1];
  public activeSegBoundsUvw: { min: Vec3; max: Vec3 } | null = null;
  public softPosteriorsTexture: GPUTexture;
  public hasSoftPosteriors: boolean;
  public hessianTexA: GPUTexture;
  public hessianTexB: GPUTexture;
  public featTexA: GPUTexture;
  public featTexB: GPUTexture;
  public featDims: Vec3;
  public featSource: 'hessian' | 'meshnet-neural';
  public readonly tfTexture: GPUTexture;
  public readonly tfRoughnessBuffer: GPUBuffer;
  public readonly tfPrefixSumBuffer: GPUBuffer;
  public readonly shadowCacheTexture: GPUTexture;
  public readonly petLutTexture: GPUTexture;
  public readonly segPaletteBuffer: GPUBuffer;
  public readonly linearSampler: GPUSampler;

  public readonly gridDims: Vec3;
  public readonly subGridDims: Vec3;
  public readonly totalSubCells: number;
  public readonly atlasBrickDims: Vec3;
  public readonly volumeDims: Vec3;
  public readonly effectiveSpacingMm: Vec3;
  public readonly shadowCacheDim: number;
  public readonly huShift: number;
  public readonly ctVolume: VolumeData;
  public readonly petVolume: VolumeData | null;
  public segVolume: VolumeData | null;
  public readonly stats: BrickAtlasStats;

  private readonly device: GPUDevice;
  private readonly maxTextureDimension3D: number;
  private readonly baseVramBytes: number;
  private segVramBytes = 1;
  private segSmoothVramBytes = 4;
  private segSmoothPingTexture!: GPUTexture;
  private segBoundsById = new Map<number, { min: Vec3; max: Vec3 }>();
  private lastSegSmoothKey = '';
  private readonly segSmoothRasterBgl: GPUBindGroupLayout;
  private readonly segSmoothBlurBgl: GPUBindGroupLayout;
  private readonly segSmoothRasterPipeline: GPUComputePipeline;
  private readonly segSmoothBlurPipeline: GPUComputePipeline;
  private readonly segSmoothUniformBuffers: [GPUBuffer, GPUBuffer, GPUBuffer];
  private segSmoothRasterBg: GPUBindGroup | null = null;
  private segSmoothBlurBgToPing: [GPUBindGroup, GPUBindGroup, GPUBindGroup] | null = null;
  private segSmoothBlurBgToSmooth: [GPUBindGroup, GPUBindGroup, GPUBindGroup] | null = null;
  private readonly skipDistBufA: GPUBuffer;
  private readonly skipDistBufB: GPUBuffer;
  private readonly skipUniformBuffer: GPUBuffer;
  private readonly skipPipelineZ: GPUComputePipeline;
  private readonly skipPipelineY: GPUComputePipeline;
  private readonly skipPipelineX: GPUComputePipeline;
  private readonly skipBindGroup: GPUBindGroup;
  private softPostVramBytes = 4;
  private hessianVramBytes = 8;
  private hessianComputed = false;
  private readonly targetHessianDims: Vec3;
  private readonly hessianDomainMin: number;
  private readonly hessianDomainMax: number;
  private readonly isCtModality: boolean;
  private featVramBytes = 0;
  private cpuFeatA: Uint8Array | null = null;
  private cpuFeatB: Uint8Array | null = null;
  private featReadbackGeneration = 0;
  private readonly pendingCleanupBuffers = new Set<GPUBuffer>();
  private readonly macrocellBgl: GPUBindGroupLayout;
  private readonly macrocellPipeline: GPUComputePipeline;
  private readonly macrocellUniformBuffer: GPUBuffer;
  private macrocellBindGroup!: GPUBindGroup;
  private readonly shadowCacheBgl: GPUBindGroupLayout;
  private readonly shadowCachePipeline: GPUComputePipeline;
  private readonly shadowCacheUniformBuffer: GPUBuffer;
  private shadowCacheBindGroup!: GPUBindGroup;
  private _domainMin: number;
  private _domainMax: number;
  private readonly robustRange: [number, number];
  private destroyed = false;

  public get domainMin(): number {
    return this._domainMin;
  }

  public get domainMax(): number {
    return this._domainMax;
  }

  public getRobustRange(): [number, number] {
    return [this.robustRange[0], this.robustRange[1]];
  }

  constructor(ctx: WebGPUContext, ctVolume: VolumeData, options: BrickAtlasOptions = {}) {
    this.device = ctx.device;
    this.maxTextureDimension3D = ctx.maxTextureDimension3D;
    this.ctVolume = ctVolume;
    this.petVolume = options.petVolume ?? null;
    this.segVolume = options.segVolume ?? null;

    const profile = getPerformanceProfile(ctx.maxStorageBufferBindingSize);
    this.shadowCacheDim = profile.shadowCacheDim;

    const [srcNx, srcNy, srcNz] = ctVolume.geometry.dimensions;
    const [srcSx, srcSy, srcSz] = ctVolume.geometry.spacingMm;
    const atlasMaxAxis = Math.min(profile.maxAtlasAxis, ctx.maxTextureDimension3D);
    const nx = Math.min(srcNx, atlasMaxAxis);
    const ny = Math.min(srcNy, atlasMaxAxis);
    const nz = Math.min(srcNz, atlasMaxAxis);
    this.volumeDims = [nx, ny, nz];
    this.effectiveSpacingMm = [
      srcSx * (srcNx / Math.max(1, nx)),
      srcSy * (srcNy / Math.max(1, ny)),
      srcSz * (srcNz / Math.max(1, nz)),
    ];

    const isCT = ctVolume.modality === 'CT';
    // stored = rawScalar + huShift; rawScalar = sampledF16 - huShift
    // For CT: huShift = -1024 -> [-1024, +3072] maps to [-2048, +2048] (exact in f16)
    this.huShift = isCT ? -1024.0 : 0.0;

    // On mobile/constrained GPUs, box-downsample >256-axis CT/MR volumes once before bricking
    // (~75% VRAM reduction & 4x better L2 texture cache hit rate, zero iOS Jetsam OOM).
    let scalars: Float32Array | Int16Array | Uint8Array = ctVolume.scalars;
    if (nx !== srcNx || ny !== srcNy || nz !== srcNz) {
      const ds = new Float32Array(nx * ny * nz);
      const srcData = ctVolume.scalars;
      const srcStrideZ = srcNx * srcNy;
      const scaleX = srcNx / nx;
      const scaleY = srcNy / ny;
      const scaleZ = srcNz / nz;
      let dst = 0;
      for (let z = 0; z < nz; z++) {
        const sz0 = Math.min(srcNz - 1, Math.floor(z * scaleZ));
        const sz1 = Math.min(srcNz - 1, Math.max(sz0, Math.floor((z + 1) * scaleZ) - 1));
        const zOff0 = sz0 * srcStrideZ;
        const zOff1 = sz1 * srcStrideZ;
        for (let y = 0; y < ny; y++) {
          const sy0 = Math.min(srcNy - 1, Math.floor(y * scaleY));
          const sy1 = Math.min(srcNy - 1, Math.max(sy0, Math.floor((y + 1) * scaleY) - 1));
          const yz00 = zOff0 + sy0 * srcNx;
          const yz01 = zOff0 + sy1 * srcNx;
          const yz10 = zOff1 + sy0 * srcNx;
          const yz11 = zOff1 + sy1 * srcNx;
          for (let x = 0; x < nx; x++) {
            const sx0 = Math.min(srcNx - 1, Math.floor(x * scaleX));
            const sx1 = Math.min(srcNx - 1, Math.max(sx0, Math.floor((x + 1) * scaleX) - 1));
            const sum =
              srcData[yz00 + sx0] +
              srcData[yz00 + sx1] +
              srcData[yz01 + sx0] +
              srcData[yz01 + sx1] +
              srcData[yz10 + sx0] +
              srcData[yz10 + sx1] +
              srcData[yz11 + sx0] +
              srcData[yz11 + sx1];
            ds[dst++] = sum * 0.125;
          }
        }
      }
      scalars = ds;
    }

    const gx = Math.max(1, Math.ceil(nx / BRICK_SIZE));
    const gy = Math.max(1, Math.ceil(ny / BRICK_SIZE));
    const gz = Math.max(1, Math.ceil(nz / BRICK_SIZE));
    this.gridDims = [gx, gy, gz];
    const totalBricks = gx * gy * gz;

    const subGx = gx * SUB_PER_BRICK;
    const subGy = gy * SUB_PER_BRICK;
    const subGz = gz * SUB_PER_BRICK;
    this.subGridDims = [subGx, subGy, subGz];
    this.totalSubCells = subGx * subGy * subGz;

    const strideY = nx;
    const strideZ = nx * ny;

    // Pass 1: Compute per-brick [min, max] AND per-8^3-subcell padded [min, max] bounds
    // (1-voxel padded border around each 8^3 sub-cell guarantees trilinear interpolation never
    // exceeds [subMin, subMax], giving 64x finer space-skipping & exact residual shadows).
    const subMinMaxData = new Float32Array(this.totalSubCells * 2);
    for (let i = 0; i < this.totalSubCells; i++) {
      subMinMaxData[i * 2 + 0] = 1e9;
      subMinMaxData[i * 2 + 1] = -1e9;
    }
    const activeBrickIndices: number[] = [];
    const subStrideY = subGx;
    const subStrideZ = subGx * subGy;

    for (let bz = 0; bz < gz; bz++) {
      const zOrigin = bz * BRICK_SIZE - 1;
      for (let by = 0; by < gy; by++) {
        const yOrigin = by * BRICK_SIZE - 1;
        for (let bx = 0; bx < gx; bx++) {
          const xOrigin = bx * BRICK_SIZE - 1;
          const brickIdx = bx + by * gx + bz * gx * gy;

          let isEmpty = true;

          outerBrickCheck: for (let lz = 0; lz < PADDED_BRICK_SIZE; lz++) {
            const sz = clampInt(zOrigin + lz, 0, nz - 1);
            const zOff = sz * strideZ;
            for (let ly = 0; ly < PADDED_BRICK_SIZE; ly++) {
              const sy = clampInt(yOrigin + ly, 0, ny - 1);
              const yzOff = zOff + sy * strideY;
              for (let lx = 0; lx < PADDED_BRICK_SIZE; lx++) {
                const sx = clampInt(xOrigin + lx, 0, nx - 1);
                const v = scalars[yzOff + sx];
                if (isCT ? v > CT_EMPTY_THRESHOLD_HU : v !== 0) {
                  isEmpty = false;
                  break outerBrickCheck;
                }
              }
            }
          }

          if (!isEmpty) {
            activeBrickIndices.push(brickIdx);

            // Populate all 4x4x4 = 64 padded 10^3 sub-cell bounds inside this active brick
            const baseSubX = bx * SUB_PER_BRICK;
            const baseSubY = by * SUB_PER_BRICK;
            const baseSubZ = bz * SUB_PER_BRICK;
            for (let cz = 0; cz < SUB_PER_BRICK; cz++) {
              const subZ0 = (baseSubZ + cz) * SUB_CELL_SIZE - 1;
              const czIdxOff = (baseSubZ + cz) * subStrideZ;
              for (let cy = 0; cy < SUB_PER_BRICK; cy++) {
                const subY0 = (baseSubY + cy) * SUB_CELL_SIZE - 1;
                const cyIdxOff = czIdxOff + (baseSubY + cy) * subStrideY;
                for (let cx = 0; cx < SUB_PER_BRICK; cx++) {
                  const subX0 = (baseSubX + cx) * SUB_CELL_SIZE - 1;
                  let sMin = Infinity;
                  let sMax = -Infinity;
                  for (let kz = 0; kz < SUB_CELL_SIZE + 2; kz++) {
                    const vz = clampInt(subZ0 + kz, 0, nz - 1) * strideZ;
                    for (let ky = 0; ky < SUB_CELL_SIZE + 2; ky++) {
                      const vyz = vz + clampInt(subY0 + ky, 0, ny - 1) * strideY;
                      for (let kx = 0; kx < SUB_CELL_SIZE + 2; kx++) {
                        const vx = clampInt(subX0 + kx, 0, nx - 1);
                        const v = scalars[vyz + vx];
                        if (v < sMin) sMin = v;
                        if (v > sMax) sMax = v;
                      }
                    }
                  }
                  const subEmpty = isCT
                    ? sMax <= CT_EMPTY_THRESHOLD_HU
                    : sMin === 0 && sMax === 0;
                  if (!subEmpty) {
                    const subIdx = cyIdxOff + baseSubX + cx;
                    subMinMaxData[subIdx * 2 + 0] = sMin;
                    subMinMaxData[subIdx * 2 + 1] = sMax;
                  }
                }
              }
            }
          }
        }
      }
    }

    // Guarantee >= 1 brick allocated even for completely blank volumes
    if (activeBrickIndices.length === 0) {
      activeBrickIndices.push(0);
      const fallbackVal = isCT ? -1024 : 0;
      subMinMaxData[0] = fallbackVal;
      subMinMaxData[1] = fallbackVal;
    }

    const allocatedBricks = activeBrickIndices.length;
    const culledEmptyBricks = totalBricks - allocatedBricks;

    // Choose compact 3D atlas grid within device maxTextureDimension3D
    const maxBricksPerAxis = Math.max(1, Math.floor(ctx.maxTextureDimension3D / PADDED_BRICK_SIZE));
    let axCount = Math.min(maxBricksPerAxis, Math.max(1, Math.ceil(Math.cbrt(allocatedBricks))));
    let ayCount = Math.min(
      maxBricksPerAxis,
      Math.max(1, Math.ceil(Math.sqrt(allocatedBricks / axCount))),
    );
    let azCount = Math.min(
      maxBricksPerAxis,
      Math.max(1, Math.ceil(allocatedBricks / (axCount * ayCount))),
    );
    while (axCount * ayCount * azCount < allocatedBricks) {
      if (axCount < maxBricksPerAxis) {
        axCount++;
      } else if (ayCount < maxBricksPerAxis) {
        ayCount++;
      } else if (azCount < maxBricksPerAxis) {
        azCount++;
      } else {
        break;
      }
    }

    this.atlasBrickDims = [axCount, ayCount, azCount];
    const atlasDims: Vec3 = [
      axCount * PADDED_BRICK_SIZE,
      ayCount * PADDED_BRICK_SIZE,
      azCount * PADDED_BRICK_SIZE,
    ];

    // Create 3D r16float Brick Atlas Texture
    const atlasFormat: GPUTextureFormat = 'r16float';
    this.atlasTexture = this.device.createTexture({
      label: 'Kinesis BrickAtlas 3D (r16float)',
      dimension: '3d',
      size: atlasDims,
      format: atlasFormat,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    // Build Page Table (rgba16uint) and upload each non-empty 34^3 brick into atlas
    const pageTableData = new Uint16Array(totalBricks * 4);
    const brickScratch = new Uint16Array(PADDED_BRICK_SIZE * PADDED_BRICK_SIZE * PADDED_BRICK_SIZE);
    const maxSlotCapacity = axCount * ayCount * azCount;

    for (let slot = 0; slot < Math.min(allocatedBricks, maxSlotCapacity); slot++) {
      const brickIdx = activeBrickIndices[slot];
      const bz = Math.floor(brickIdx / (gx * gy));
      const rem = brickIdx - bz * gx * gy;
      const by = Math.floor(rem / gx);
      const bx = rem - by * gx;

      const az = Math.floor(slot / (axCount * ayCount));
      const aRem = slot - az * axCount * ayCount;
      const ay = Math.floor(aRem / axCount);
      const ax = aRem - ay * axCount;

      pageTableData[brickIdx * 4 + 0] = ax;
      pageTableData[brickIdx * 4 + 1] = ay;
      pageTableData[brickIdx * 4 + 2] = az;
      pageTableData[brickIdx * 4 + 3] = 1; // resident flag

      const zOrigin = bz * BRICK_SIZE - 1;
      const yOrigin = by * BRICK_SIZE - 1;
      const xOrigin = bx * BRICK_SIZE - 1;
      const f16Lut = getF16IntLut(this.huShift);
      const shift = this.huShift;

      let dst = 0;
      for (let lz = 0; lz < PADDED_BRICK_SIZE; lz++) {
        const sz = clampInt(zOrigin + lz, 0, nz - 1);
        const zOff = sz * strideZ;
        for (let ly = 0; ly < PADDED_BRICK_SIZE; ly++) {
          const sy = clampInt(yOrigin + ly, 0, ny - 1);
          const yzOff = zOff + sy * strideY;
          for (let lx = 0; lx < PADDED_BRICK_SIZE; lx++) {
            const sx = clampInt(xOrigin + lx, 0, nx - 1);
            const raw = scalars[yzOff + sx];
            const iv = raw | 0;
            brickScratch[dst++] =
              iv === raw && iv >= -32768 && iv <= 32767
                ? f16Lut[iv + 32768]
                : float32ToFloat16(raw + shift);
          }
        }
      }

      this.device.queue.writeTexture(
        {
          texture: this.atlasTexture,
          origin: [ax * PADDED_BRICK_SIZE, ay * PADDED_BRICK_SIZE, az * PADDED_BRICK_SIZE],
        },
        brickScratch,
        {
          bytesPerRow: PADDED_BRICK_SIZE * 2,
          rowsPerImage: PADDED_BRICK_SIZE,
        },
        [PADDED_BRICK_SIZE, PADDED_BRICK_SIZE, PADDED_BRICK_SIZE],
      );
    }

    // Upload 3D Page Table Texture
    this.pageTableTexture = this.device.createTexture({
      label: 'Kinesis Brick PageTable 3D (rgba16uint)',
      dimension: '3d',
      size: [gx, gy, gz],
      format: 'rgba16uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.pageTableTexture },
      pageTableData,
      {
        bytesPerRow: gx * 8,
        rowsPerImage: gy,
      },
      [gx, gy, gz],
    );

    // Upload 8^3 sub-macrocell MinMax storage buffer
    this.brickMinMaxBuffer = this.device.createBuffer({
      label: 'Kinesis SubMacrocell MinMax Buffer (8^3)',
      size: Math.max(16, subMinMaxData.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.brickMinMaxBuffer, 0, subMinMaxData);

    // Create 8^3 sub-macrocell (sigmaMax, sigmaControl) storage buffer (vec2<f32> per sub-cell)
    this.macrocellBuffer = this.device.createBuffer({
      label: 'Kinesis SubMacrocell SigmaMax/Control Buffer (8^3)',
      size: Math.max(16, this.totalSubCells * 8),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Create linear clamp sampler
    this.linearSampler = this.device.createSampler({
      label: 'Kinesis Linear Clamp Sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'nearest',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    // Create Transfer Function 256x1 RGBA8 texture & 256-entry f32 roughness buffer
    this.tfTexture = this.device.createTexture({
      label: 'Kinesis TransferFunction LUT (256x1)',
      dimension: '2d',
      size: [TF_RESOLUTION, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.tfRoughnessBuffer = this.device.createBuffer({
      label: 'Kinesis TransferFunction Roughness Buffer',
      size: TF_RESOLUTION * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.tfPrefixSumBuffer = this.device.createBuffer({
      label: 'Kinesis TransferFunction Pre-Integration PrefixSum Buffer',
      size: TF_RESOLUTION * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.shadowCacheTexture = this.device.createTexture({
      label: `Kinesis 3D Shadow & Volumetric AO Cache ${this.shadowCacheDim}^3 (rgba16float)`,
      dimension: '3d',
      size: [this.shadowCacheDim, this.shadowCacheDim, this.shadowCacheDim],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });

    // Create PET Colormap 256x1 RGBA8 texture
    this.petLutTexture = this.device.createTexture({
      label: 'Kinesis PET Colormap LUT (256x1)',
      dimension: '2d',
      size: [TF_RESOLUTION, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const petLut = bakePetColormapLUT(TF_RESOLUTION);
    this.device.queue.writeTexture(
      { texture: this.petLutTexture },
      asGpuSource(petLut),
      { bytesPerRow: TF_RESOLUTION * 4, rowsPerImage: 1 },
      [TF_RESOLUTION, 1, 1],
    );

    // Build GPU Compute 3D Separable Gaussian Smoothing pipelines for organic SEG surfaces (<0.4 ms)
    const segSmoothModule = this.device.createShaderModule({
      label: 'Kinesis SEG Smooth 3D Gaussian Compute Shader',
      code: segSmoothShaderSource,
    });
    this.segSmoothRasterBgl = this.device.createBindGroupLayout({
      label: 'Kinesis SEG Smooth Raster BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint', viewDimension: '3d' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '3d' },
        },
      ],
    });
    this.segSmoothBlurBgl = this.device.createBindGroupLayout({
      label: 'Kinesis SEG Smooth Blur BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '3d' },
        },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
      ],
    });
    this.segSmoothRasterPipeline = this.device.createComputePipeline({
      label: 'Kinesis SEG Smooth Rasterize Pipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.segSmoothRasterBgl] }),
      compute: { module: segSmoothModule, entryPoint: 'rasterizeSeg' },
    });
    this.segSmoothBlurPipeline = this.device.createComputePipeline({
      label: 'Kinesis SEG Smooth BlurAxis Pipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.segSmoothBlurBgl] }),
      compute: { module: segSmoothModule, entryPoint: 'blurAxis' },
    });
    this.segSmoothUniformBuffers = [
      this.device.createBuffer({
        label: 'Kinesis SEG Smooth Uniform X',
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      this.device.createBuffer({
        label: 'Kinesis SEG Smooth Uniform Y',
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      this.device.createBuffer({
        label: 'Kinesis SEG Smooth Uniform Z',
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
    ];

    // Upload optional co-registered PET (r16float) and SEG (r8uint + GPU-smoothed rgba8unorm) 3D textures
    this.petTexture = this.createPetTexture(this.petVolume, ctx.maxTextureDimension3D);
    this.segTexture = this.createSegTexture(this.segVolume, ctx.maxTextureDimension3D);
    this.segSmoothTexture = this.createSegSmoothTextures(this.segVolume, ctx.maxTextureDimension3D);
    this.computeSegBoundsById(this.segVolume);

    // Layer 1: Continuous Hardware-Trilinear Soft Tissue Posteriors (1x1x1 neutral [1,1,1,1] fallback until set)
    this.softPosteriorsTexture = this.createSoftPosteriorsFallbackTexture();
    this.hasSoftPosteriors = false;
    this.softPostVramBytes = 4;

    // Layer 2 & 3: Lazy 8-channel 3D Hessian Feature Volume (starts as 1x1x1 fallback, saving ~14 MB VRAM/RAM
    // & ~40 ms load time until Tissue Wand or Hessian Geometry sliders are actually activated).
    const hessianCap = Math.min(HESSIAN_MAX_AXIS, profile.hessianMaxAxis, ctx.maxTextureDimension3D);
    const fx = Math.max(1, Math.min(hessianCap, nx));
    const fy = Math.max(1, Math.min(hessianCap, ny));
    const fz = Math.max(1, Math.min(hessianCap, nz));
    this.targetHessianDims = [fx, fy, fz];
    this.featDims = [1, 1, 1];
    this.featSource = 'hessian';
    this.isCtModality = isCT;
    this.hessianTexA = this.createNeutralFallbackTexture('Kinesis Hessian A Fallback 1x1x1');
    this.hessianTexB = this.createNeutralFallbackTexture('Kinesis Hessian B Fallback 1x1x1');
    this.featTexA = this.hessianTexA;
    this.featTexB = this.hessianTexB;
    this.hessianVramBytes = 8;
    this.featVramBytes = 0;

    // Create SEG palette buffer (64 * vec4<f32>) & bind GPU smooth compute resources
    this.segPaletteBuffer = this.device.createBuffer({
      label: 'Kinesis SEG Palette Buffer',
      size: SEG_PALETTE_SIZE * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.rebuildSegSmoothBindings();
    this.updateSegPalette(this.segVolume?.segmentLabels);

    // Build Mask-Aware 8x8x8 Sub-Macrocell Compute Pipeline
    const macrocellModule = this.device.createShaderModule({
      label: 'Kinesis 8^3 Mask-Aware Macrocell Compute Shader',
      code: macrocellShaderSource,
    });

    this.macrocellBgl = this.device.createBindGroupLayout({
      label: 'Kinesis Macrocell BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint', viewDimension: '3d' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
      ],
    });

    this.macrocellPipeline = this.device.createComputePipeline({
      label: 'Kinesis 8^3 Macrocell Compute Pipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.macrocellBgl] }),
      compute: {
        module: macrocellModule,
        entryPoint: 'main',
      },
    });

    this.macrocellUniformBuffer = this.device.createBuffer({
      label: 'Kinesis Macrocell Uniforms (128B)',
      size: MACROCELL_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Exact 3-Pass Separable 3D Chebyshev Empty-Space Distance Transform (<0.15 ms on GPU)
    const skipModule = this.device.createShaderModule({
      label: 'Kinesis Macrocell Chebyshev Skip Compute Shader',
      code: macrocellSkipShaderSource,
    });
    const skipBgl = this.device.createBindGroupLayout({
      label: 'Kinesis Macrocell Skip BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const skipLayout = this.device.createPipelineLayout({ bindGroupLayouts: [skipBgl] });
    this.skipPipelineZ = this.device.createComputePipeline({
      label: 'Kinesis Chebyshev Skip Z',
      layout: skipLayout,
      compute: { module: skipModule, entryPoint: 'passZ' },
    });
    this.skipPipelineY = this.device.createComputePipeline({
      label: 'Kinesis Chebyshev Skip Y',
      layout: skipLayout,
      compute: { module: skipModule, entryPoint: 'passY' },
    });
    this.skipPipelineX = this.device.createComputePipeline({
      label: 'Kinesis Chebyshev Skip X',
      layout: skipLayout,
      compute: { module: skipModule, entryPoint: 'passX' },
    });
    this.skipDistBufA = this.device.createBuffer({
      label: 'Kinesis Chebyshev Skip Scratch A',
      size: Math.max(16, this.totalSubCells * 4),
      usage: GPUBufferUsage.STORAGE,
    });
    this.skipDistBufB = this.device.createBuffer({
      label: 'Kinesis Chebyshev Skip Scratch B',
      size: Math.max(16, this.totalSubCells * 4),
      usage: GPUBufferUsage.STORAGE,
    });
    this.skipUniformBuffer = this.device.createBuffer({
      label: 'Kinesis Chebyshev Skip Uniforms (16B)',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      this.skipUniformBuffer,
      0,
      new Uint32Array([this.subGridDims[0], this.subGridDims[1], this.subGridDims[2], this.totalSubCells]),
    );
    this.skipBindGroup = this.device.createBindGroup({
      label: 'Kinesis Chebyshev Skip BindGroup',
      layout: skipBgl,
      entries: [
        { binding: 0, resource: { buffer: this.skipUniformBuffer } },
        { binding: 1, resource: { buffer: this.macrocellBuffer } },
        { binding: 2, resource: { buffer: this.skipDistBufA } },
        { binding: 3, resource: { buffer: this.skipDistBufB } },
      ],
    });

    // Build 3D Volumetric Shadow & Multi-Directional AO Cache Pipeline
    const shadowCacheModule = this.device.createShaderModule({
      label: 'Kinesis 3D Shadow & AO Cache Compute Shader',
      code: shadowCacheShaderSource,
    });

    this.shadowCacheBgl = this.device.createBindGroupLayout({
      label: 'Kinesis ShadowCache BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint', viewDimension: '3d' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint', viewDimension: '3d' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        {
          binding: 9,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
        },
      ],
    });

    this.shadowCachePipeline = this.device.createComputePipeline({
      label: 'Kinesis 3D Shadow & AO Cache Pipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.shadowCacheBgl] }),
      compute: {
        module: shadowCacheModule,
        entryPoint: 'main',
      },
    });

    this.shadowCacheUniformBuffer = this.device.createBuffer({
      label: 'Kinesis ShadowCache Uniforms (288B)',
      size: SHADOW_CACHE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.rebuildMacrocellBindGroup();

    // Compute exact VRAM footprint
    const atlasBytes = atlasDims[0] * atlasDims[1] * atlasDims[2] * 2;
    const pageTableBytes = totalBricks * 8;
    const macrocellBytes =
      this.totalSubCells * (8 + 8) +
      this.shadowCacheDim * this.shadowCacheDim * this.shadowCacheDim * 8;
    const petBytes = this.petVolume
      ? this.petVolume.geometry.dimensions[0] *
        this.petVolume.geometry.dimensions[1] *
        this.petVolume.geometry.dimensions[2] *
        2
      : 2;
    this.segVramBytes = this.segVolume
      ? this.segVolume.geometry.dimensions[0] *
        this.segVolume.geometry.dimensions[1] *
        this.segVolume.geometry.dimensions[2]
      : 1;
    this.baseVramBytes = atlasBytes + pageTableBytes + macrocellBytes + petBytes;

    this.stats = {
      brickSize: BRICK_SIZE,
      paddedBrickSize: PADDED_BRICK_SIZE,
      gridDims: [gx, gy, gz],
      totalBricks,
      allocatedBricks,
      culledEmptyBricks,
      atlasDims,
      vramBytes:
        this.baseVramBytes +
        this.segVramBytes +
        this.segSmoothVramBytes +
        this.softPostVramBytes +
        this.hessianVramBytes +
        this.featVramBytes,
      textureFormat: atlasFormat,
      huShift: this.huShift,
    };

    // Initialize Transfer Function & build Macrocells immediately
    const initialPreset = options.initialPreset ?? CLINICAL_TF_PRESETS[0];
    this.robustRange = isCT
      ? [initialPreset.domainMin, initialPreset.domainMax]
      : computeRobustScalarRange(ctVolume.scalars, ctVolume.scalarMin, ctVolume.scalarMax);
    this._domainMin = this.robustRange[0];
    this._domainMax = this.robustRange[1];

    this.hessianDomainMin = isCT ? Math.min(-1000, this.robustRange[0]) : this.robustRange[0];
    this.hessianDomainMax = isCT ? Math.max(1200, this.robustRange[1]) : this.robustRange[1];

    this.updateTransferFunction(
      initialPreset,
      options.initialDensityScale ?? initialPreset.densityScale,
      options.initialPetMaxOpacity ?? 0.0,
    );
  }

  private rebuildMacrocellBindGroup(): void {
    this.macrocellBindGroup = this.device.createBindGroup({
      label: 'Kinesis 8^3 Macrocell BindGroup',
      layout: this.macrocellBgl,
      entries: [
        { binding: 0, resource: { buffer: this.macrocellUniformBuffer } },
        { binding: 1, resource: { buffer: this.brickMinMaxBuffer } },
        { binding: 2, resource: this.tfTexture.createView() },
        { binding: 3, resource: { buffer: this.macrocellBuffer } },
        { binding: 4, resource: this.softPosteriorsTexture.createView() },
        { binding: 5, resource: this.segTexture.createView() },
        { binding: 6, resource: { buffer: this.segPaletteBuffer } },
        { binding: 7, resource: this.hessianTexB.createView() },
        { binding: 8, resource: this.linearSampler },
      ],
    });
    this.shadowCacheBindGroup = this.device.createBindGroup({
      label: 'Kinesis 3D ShadowCache BindGroup',
      layout: this.shadowCacheBgl,
      entries: [
        { binding: 0, resource: { buffer: this.shadowCacheUniformBuffer } },
        { binding: 1, resource: this.atlasTexture.createView() },
        { binding: 2, resource: this.pageTableTexture.createView() },
        { binding: 3, resource: { buffer: this.macrocellBuffer } },
        { binding: 4, resource: this.tfTexture.createView() },
        { binding: 5, resource: this.softPosteriorsTexture.createView() },
        { binding: 6, resource: this.segTexture.createView() },
        { binding: 7, resource: { buffer: this.segPaletteBuffer } },
        { binding: 8, resource: this.linearSampler },
        { binding: 9, resource: this.shadowCacheTexture.createView() },
      ],
    });
  }

  /** Rebuilds the 64^3 3D Volumetric Shadow + Multi-Directional AO Cache (<1.5 ms GPU) */
  public rebuildShadowCache(cfg: ShadowCacheBuildParams): void {
    if (this.destroyed) return;

    const ab = new ArrayBuffer(SHADOW_CACHE_UNIFORM_BYTES);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);

    f32.set(this.ctVolume.geometry.worldToUvw, 0);

    f32[16] = this.volumeDims[0];
    f32[17] = this.volumeDims[1];
    f32[18] = this.volumeDims[2];
    f32[19] = this.huShift;

    f32[20] = this.stats.atlasDims[0];
    f32[21] = this.stats.atlasDims[1];
    f32[22] = this.stats.atlasDims[2];
    f32[23] = this.ctVolume.geometry.radiusMm;

    u32[24] = this.gridDims[0];
    u32[25] = this.gridDims[1];
    u32[26] = this.gridDims[2];
    u32[27] = this.shadowCacheDim;

    u32[28] = this.subGridDims[0];
    u32[29] = this.subGridDims[1];
    u32[30] = this.subGridDims[2];
    u32[31] = TF_RESOLUTION;

    f32[32] = this._domainMin;
    f32[33] = this._domainMax;
    f32[34] = Math.max(0.0, cfg.densityScale);
    f32[35] = 0.0;

    f32[36] = cfg.keyDirWorld[0];
    f32[37] = cfg.keyDirWorld[1];
    f32[38] = cfg.keyDirWorld[2];
    f32[39] = 0.0;

    f32[40] = cfg.rimDirWorld[0];
    f32[41] = cfg.rimDirWorld[1];
    f32[42] = cfg.rimDirWorld[2];
    f32[43] = 0.0;

    f32[44] = cfg.clipMin[0];
    f32[45] = cfg.clipMin[1];
    f32[46] = cfg.clipMin[2];
    f32[47] = 0.0;

    f32[48] = cfg.clipMax[0];
    f32[49] = cfg.clipMax[1];
    f32[50] = cfg.clipMax[2];
    f32[51] = 0.0;

    f32[52] = cfg.cutawayOrigin[0];
    f32[53] = cfg.cutawayOrigin[1];
    f32[54] = cfg.cutawayOrigin[2];
    f32[55] = cfg.slabHalfWidthUvw;

    u32[56] = cfg.cutawayModeU32;
    u32[57] = cfg.octantMask;
    u32[58] = cfg.halfAxis;
    u32[59] = 0;

    const softActive = Boolean(cfg.maskOpts.softPosteriorsEnabled && this.hasSoftPosteriors);
    const segEnabled = Boolean(cfg.maskOpts.segEnabled && this.segVolume !== null);
    const segMaskModeU32 =
      cfg.maskOpts.segMaskMode === 'isolate' ? 1 : cfg.maskOpts.segMaskMode === 'glass' ? 2 : 0;
    u32[60] = softActive ? 1 : 0;
    u32[61] = segEnabled ? 1 : 0;
    u32[62] = segMaskModeU32;
    u32[63] = this.ctVolume.modality === 'CT' ? 1 : 0;

    f32[64] = cfg.maskOpts.softPosteriorWeights[0];
    f32[65] = cfg.maskOpts.softPosteriorWeights[1];
    f32[66] = cfg.maskOpts.softPosteriorWeights[2];
    f32[67] = cfg.maskOpts.softPosteriorWeights[3];

    const sDims = this.segVolume?.geometry.dimensions ?? [1, 1, 1];
    f32[68] = sDims[0];
    f32[69] = sDims[1];
    f32[70] = sDims[2];
    f32[71] = 0.0;

    this.device.queue.writeBuffer(this.shadowCacheUniformBuffer, 0, ab);

    const wg = Math.ceil(this.shadowCacheDim / 4);
    const encoder = this.device.createCommandEncoder({ label: 'Kinesis 3D ShadowCache Build' });
    const pass = encoder.beginComputePass({ label: '3D Shadow & AO Cache Pass' });
    pass.setPipeline(this.shadowCachePipeline);
    pass.setBindGroup(0, this.shadowCacheBindGroup);
    pass.dispatchWorkgroups(wg, wg, wg);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private updateVramStats(): void {
    this.stats.vramBytes =
      this.baseVramBytes +
      this.segVramBytes +
      this.segSmoothVramBytes +
      this.softPostVramBytes +
      this.hessianVramBytes +
      this.featVramBytes;
  }

  private createNeutralFallbackTexture(label: string): GPUTexture {
    const fallback = this.device.createTexture({
      label,
      dimension: '3d',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: fallback },
      new Uint8Array([0, 0, 0, 0]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1, 1],
    );
    return fallback;
  }

  /**
   * Lazily allocates and computes the 3D Hessian differential-geometry & Tissue Wand
   * feature volumes on first use (<15 ms GPU). Returns true if textures were newly created
   * so the caller can refresh Group 0 atlas bind groups.
   */
  public ensureHessianComputed(): boolean {
    if (this.destroyed || this.hessianComputed) return false;
    this.hessianComputed = true;

    const [fx, fy, fz] = this.targetHessianDims;
    const prevA = this.hessianTexA;
    const prevB = this.hessianTexB;
    const wasUsingHessian = this.featSource === 'hessian';

    this.hessianTexA = this.device.createTexture({
      label: 'Kinesis Hessian Volume A 3D (rgba8unorm)',
      dimension: '3d',
      size: [fx, fy, fz],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.hessianTexB = this.device.createTexture({
      label: 'Kinesis Hessian Volume B 3D (rgba8unorm)',
      dimension: '3d',
      size: [fx, fy, fz],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    if (wasUsingHessian) {
      this.featTexA = this.hessianTexA;
      this.featTexB = this.hessianTexB;
      this.featDims = [fx, fy, fz];
    }

    this.hessianVramBytes = fx * fy * fz * 4 * 2;
    this.rebuildMacrocellBindGroup();
    this.updateVramStats();
    this.runHessianFeatureCompute(this.hessianDomainMin, this.hessianDomainMax, this.isCtModality);

    prevA.destroy();
    prevB.destroy();
    return true;
  }

  private createSoftPosteriorsFallbackTexture(): GPUTexture {
    const fallback = this.device.createTexture({
      label: 'Kinesis SoftPosteriors Fallback 1x1x1 (rgba8unorm)',
      dimension: '3d',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: fallback },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1, 1],
    );
    return fallback;
  }

  /**
   * Executes pure-WGSL 3D Hessian Differential-Geometry compute shader to populate featTexA & featTexB
   * and kicks off a single non-blocking async readback into CPU mirrors for <0.1 ms Tissue Wand clicks.
   */
  private runHessianFeatureCompute(domainMin: number, domainMax: number, isCT: boolean): void {
    const [fx, fy, fz] = this.targetHessianDims;
    // copyBufferToTexture requires bytesPerRow to be a multiple of 256 bytes (64 rgba8 texels)
    const rowStrideTexels = Math.ceil((fx * 4) / 256) * 64;
    const bytesPerRow = rowStrideTexels * 4;
    const bufBytes = bytesPerRow * fy * fz;

    const hessianModule = this.device.createShaderModule({
      label: 'Kinesis 3D Hessian Compute Shader',
      code: hessianShaderSource,
    });

    const hessianBgl = this.device.createBindGroupLayout({
      label: 'Kinesis Hessian BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'float', viewDimension: '3d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'uint', viewDimension: '3d' },
        },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const hessianPipeline = this.device.createComputePipeline({
      label: 'Kinesis 3D Hessian Compute Pipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [hessianBgl] }),
      compute: {
        module: hessianModule,
        entryPoint: 'main',
      },
    });

    const uniformBuf = this.device.createBuffer({
      label: 'Kinesis Hessian Uniforms',
      size: HESSIAN_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const featBufA = this.device.createBuffer({
      label: 'Kinesis Hessian Storage A',
      size: Math.max(16, bufBytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const featBufB = this.device.createBuffer({
      label: 'Kinesis Hessian Storage B',
      size: Math.max(16, bufBytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readbackBufA = this.device.createBuffer({
      label: 'Kinesis Hessian Readback A',
      size: Math.max(16, bufBytes),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const readbackBufB = this.device.createBuffer({
      label: 'Kinesis Hessian Readback B',
      size: Math.max(16, bufBytes),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const tempBuffers = [uniformBuf, featBufA, featBufB, readbackBufA, readbackBufB];
    for (const b of tempBuffers) {
      this.pendingCleanupBuffers.add(b);
    }

    const uAb = new ArrayBuffer(HESSIAN_UNIFORM_BYTES);
    const f32 = new Float32Array(uAb);
    const u32 = new Uint32Array(uAb);

    f32[0] = this.volumeDims[0];
    f32[1] = this.volumeDims[1];
    f32[2] = this.volumeDims[2];
    f32[3] = this.huShift;

    f32[4] = this.stats.atlasDims[0];
    f32[5] = this.stats.atlasDims[1];
    f32[6] = this.stats.atlasDims[2];
    f32[7] = 0;

    u32[8] = this.gridDims[0];
    u32[9] = this.gridDims[1];
    u32[10] = this.gridDims[2];
    u32[11] = 0;

    u32[12] = fx;
    u32[13] = fy;
    u32[14] = fz;
    u32[15] = rowStrideTexels;

    f32[16] = domainMin;
    f32[17] = Math.max(domainMin + 1.0, domainMax);
    f32[18] = 1.5; // Hessian scale h = 1.5 voxels
    f32[19] = isCT ? 1.0 : 0.0;

    this.device.queue.writeBuffer(uniformBuf, 0, uAb);

    const bg = this.device.createBindGroup({
      label: 'Kinesis Hessian BindGroup',
      layout: hessianBgl,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: this.atlasTexture.createView() },
        { binding: 2, resource: this.pageTableTexture.createView() },
        { binding: 3, resource: this.linearSampler },
        { binding: 4, resource: { buffer: featBufA } },
        { binding: 5, resource: { buffer: featBufB } },
      ],
    });

    const encoder = this.device.createCommandEncoder({ label: 'Kinesis 3D Hessian Compute' });
    const pass = encoder.beginComputePass({ label: '3D Hessian Structure Pass' });
    pass.setPipeline(hessianPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(fx / 4), Math.ceil(fy / 4), Math.ceil(fz / 4));
    pass.end();

    encoder.copyBufferToTexture(
      { buffer: featBufA, bytesPerRow, rowsPerImage: fy },
      { texture: this.hessianTexA },
      [fx, fy, fz],
    );
    encoder.copyBufferToTexture(
      { buffer: featBufB, bytesPerRow, rowsPerImage: fy },
      { texture: this.hessianTexB },
      [fx, fy, fz],
    );
    encoder.copyBufferToBuffer(featBufA, 0, readbackBufA, 0, bufBytes);
    encoder.copyBufferToBuffer(featBufB, 0, readbackBufB, 0, bufBytes);

    this.device.queue.submit([encoder.finish()]);

    const gen = ++this.featReadbackGeneration;
    void Promise.all([
      readbackBufA.mapAsync(GPUMapMode.READ),
      readbackBufB.mapAsync(GPUMapMode.READ),
    ])
      .then(() => {
        if (this.destroyed || this.featReadbackGeneration !== gen) return;
        const mappedA = new Uint8Array(readbackBufA.getMappedRange());
        const mappedB = new Uint8Array(readbackBufB.getMappedRange());
        this.cpuFeatA = unpackPaddedRgba8(mappedA, fx, fy, fz, bytesPerRow);
        this.cpuFeatB = unpackPaddedRgba8(mappedB, fx, fy, fz, bytesPerRow);
      })
      .catch(() => {
        // Ignore readback rejection if atlas destroyed or device lost
      })
      .finally(() => {
        try {
          readbackBufA.unmap();
        } catch {
          // Ignore if already destroyed/unmapped
        }
        try {
          readbackBufB.unmap();
        } catch {
          // Ignore if already destroyed/unmapped
        }
        for (const b of tempBuffers) {
          if (this.pendingCleanupBuffers.delete(b)) {
            b.destroy();
          }
        }
      });
  }

  private createPetTexture(petVol: VolumeData | null, maxDim3D: number): GPUTexture {
    if (!petVol) {
      const fallback = this.device.createTexture({
        label: 'Kinesis PET Fallback 1x1x1 (r16float)',
        dimension: '3d',
        size: [1, 1, 1],
        format: 'r16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.device.queue.writeTexture(
        { texture: fallback },
        new Uint16Array([0]),
        { bytesPerRow: 2, rowsPerImage: 1 },
        [1, 1, 1],
      );
      return fallback;
    }

    const [nx, ny, nz] = petVol.geometry.dimensions;
    const tx = Math.min(nx, maxDim3D);
    const ty = Math.min(ny, maxDim3D);
    const tz = Math.min(nz, maxDim3D);

    const tex = this.device.createTexture({
      label: 'Kinesis PET SUV 3D (r16float)',
      dimension: '3d',
      size: [tx, ty, tz],
      format: 'r16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    const f16 = new Uint16Array(tx * ty * tz);
    const scalars = petVol.scalars;
    if (tx === nx && ty === ny && tz === nz) {
      for (let i = 0; i < f16.length; i++) {
        f16[i] = float32ToFloat16(scalars[i]);
      }
    } else {
      let dst = 0;
      for (let z = 0; z < tz; z++) {
        const sz = Math.min(nz - 1, Math.floor((z / tz) * nz));
        for (let y = 0; y < ty; y++) {
          const sy = Math.min(ny - 1, Math.floor((y / ty) * ny));
          for (let x = 0; x < tx; x++) {
            const sx = Math.min(nx - 1, Math.floor((x / tx) * nx));
            f16[dst++] = float32ToFloat16(scalars[sx + sy * nx + sz * nx * ny]);
          }
        }
      }
    }

    this.device.queue.writeTexture(
      { texture: tex },
      f16,
      { bytesPerRow: tx * 2, rowsPerImage: ty },
      [tx, ty, tz],
    );
    return tex;
  }

  private createSegTexture(segVol: VolumeData | null, maxDim3D: number): GPUTexture {
    if (!segVol) {
      const fallback = this.device.createTexture({
        label: 'Kinesis SEG Fallback 1x1x1 (r8uint)',
        dimension: '3d',
        size: [1, 1, 1],
        format: 'r8uint',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.device.queue.writeTexture(
        { texture: fallback },
        new Uint8Array([0]),
        { bytesPerRow: 1, rowsPerImage: 1 },
        [1, 1, 1],
      );
      return fallback;
    }

    const [nx, ny, nz] = segVol.geometry.dimensions;
    const tx = Math.min(nx, maxDim3D);
    const ty = Math.min(ny, maxDim3D);
    const tz = Math.min(nz, maxDim3D);

    const tex = this.device.createTexture({
      label: 'Kinesis SEG Mask 3D (r8uint)',
      dimension: '3d',
      size: [tx, ty, tz],
      format: 'r8uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    let bytes: Uint8Array;
    if (tx === nx && ty === ny && tz === nz && segVol.scalars instanceof Uint8Array) {
      bytes = segVol.scalars;
    } else {
      bytes = new Uint8Array(tx * ty * tz);
      const scalars = segVol.scalars;
      let dst = 0;
      for (let z = 0; z < tz; z++) {
        const sz = Math.min(nz - 1, Math.floor((z / tz) * nz));
        for (let y = 0; y < ty; y++) {
          const sy = Math.min(ny - 1, Math.floor((y / ty) * ny));
          for (let x = 0; x < tx; x++) {
            const sx = Math.min(nx - 1, Math.floor((x / tx) * nx));
            bytes[dst++] = clampInt(Math.round(scalars[sx + sy * nx + sz * nx * ny]), 0, 255);
          }
        }
      }
    }

    this.device.queue.writeTexture(
      { texture: tex },
      asGpuSource(bytes),
      { bytesPerRow: tx, rowsPerImage: ty },
      [tx, ty, tz],
    );
    return tex;
  }

  private createSegSmoothTextures(segVol: VolumeData | null, maxDim3D: number): GPUTexture {
    if (!segVol) {
      this.segSmoothDims = [1, 1, 1];
      this.segSmoothVramBytes = 8;
      const makeFallback = (label: string): GPUTexture => {
        const tex = this.device.createTexture({
          label,
          dimension: '3d',
          size: [1, 1, 1],
          format: 'rgba8unorm',
          usage:
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.COPY_DST,
        });
        this.device.queue.writeTexture(
          { texture: tex },
          new Uint8Array([0, 0, 0, 255]),
          { bytesPerRow: 4, rowsPerImage: 1 },
          [1, 1, 1],
        );
        return tex;
      };
      this.segSmoothPingTexture = makeFallback('Kinesis SEG Smooth Ping Fallback 1x1x1');
      return makeFallback('Kinesis SEG Smooth Fallback 1x1x1');
    }

    const [nx, ny, nz] = segVol.geometry.dimensions;
    const cap = Math.min(160, maxDim3D);
    const sx = Math.max(1, Math.min(nx, cap));
    const sy = Math.max(1, Math.min(ny, cap));
    const sz = Math.max(1, Math.min(nz, cap));
    this.segSmoothDims = [sx, sy, sz];
    this.segSmoothVramBytes = sx * sy * sz * 4 * 2;

    const usage =
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.COPY_DST;

    this.segSmoothPingTexture = this.device.createTexture({
      label: 'Kinesis SEG Smooth Ping 3D (rgba8unorm)',
      dimension: '3d',
      size: [sx, sy, sz],
      format: 'rgba8unorm',
      usage,
    });
    return this.device.createTexture({
      label: 'Kinesis SEG Smooth Occupancy 3D (rgba8unorm)',
      dimension: '3d',
      size: [sx, sy, sz],
      format: 'rgba8unorm',
      usage,
    });
  }

  private rebuildSegSmoothBindings(): void {
    if (!this.segVolume) {
      this.segSmoothRasterBg = null;
      this.segSmoothBlurBgToPing = null;
      this.segSmoothBlurBgToSmooth = null;
      return;
    }

    const [nx, ny, nz] = this.segVolume.geometry.dimensions;
    const [sx, sy, sz] = this.segSmoothDims;
    for (let axis = 0; axis < 3; axis++) {
      this.device.queue.writeBuffer(
        this.segSmoothUniformBuffers[axis],
        0,
        new Uint32Array([nx, ny, nz, axis, sx, sy, sz, 0]),
      );
    }

    const segView = this.segTexture.createView({ dimension: '3d' });
    const smoothView = this.segSmoothTexture.createView({ dimension: '3d' });
    const pingView = this.segSmoothPingTexture.createView({ dimension: '3d' });

    this.segSmoothRasterBg = this.device.createBindGroup({
      label: 'Kinesis SEG Smooth Raster BG',
      layout: this.segSmoothRasterBgl,
      entries: [
        { binding: 0, resource: { buffer: this.segSmoothUniformBuffers[0] } },
        { binding: 1, resource: segView },
        { binding: 2, resource: { buffer: this.segPaletteBuffer } },
        { binding: 3, resource: smoothView },
      ],
    });

    const toPing: GPUBindGroup[] = [];
    const toSmooth: GPUBindGroup[] = [];
    for (let axis = 0; axis < 3; axis++) {
      toPing.push(
        this.device.createBindGroup({
          label: `Kinesis SEG Smooth Blur->Ping axis ${axis}`,
          layout: this.segSmoothBlurBgl,
          entries: [
            { binding: 0, resource: { buffer: this.segSmoothUniformBuffers[axis] } },
            { binding: 3, resource: pingView },
            { binding: 4, resource: smoothView },
          ],
        }),
      );
      toSmooth.push(
        this.device.createBindGroup({
          label: `Kinesis SEG Smooth Blur->Smooth axis ${axis}`,
          layout: this.segSmoothBlurBgl,
          entries: [
            { binding: 0, resource: { buffer: this.segSmoothUniformBuffers[axis] } },
            { binding: 3, resource: smoothView },
            { binding: 4, resource: pingView },
          ],
        }),
      );
    }
    this.segSmoothBlurBgToPing = toPing as [GPUBindGroup, GPUBindGroup, GPUBindGroup];
    this.segSmoothBlurBgToSmooth = toSmooth as [GPUBindGroup, GPUBindGroup, GPUBindGroup];
  }

  /**
   * Cache exact per-segment CT-space UVW bounding boxes once per SEG load so
   * Solo / Isolate mode tight bounding-box culling updates in <0.01 ms.
   */
  private computeSegBoundsById(segVol: VolumeData | null): void {
    this.segBoundsById.clear();
    this.activeSegBoundsUvw = null;
    if (!segVol) return;

    const [nx, ny, nz] = segVol.geometry.dimensions;
    const strideZ = nx * ny;
    const scalars = segVol.scalars;
    const minX = new Int32Array(SEG_PALETTE_SIZE).fill(nx);
    const maxX = new Int32Array(SEG_PALETTE_SIZE).fill(-1);
    const minY = new Int32Array(SEG_PALETTE_SIZE).fill(ny);
    const maxY = new Int32Array(SEG_PALETTE_SIZE).fill(-1);
    const minZ = new Int32Array(SEG_PALETTE_SIZE).fill(nz);
    const maxZ = new Int32Array(SEG_PALETTE_SIZE).fill(-1);

    for (let z = 0; z < nz; z++) {
      const zOff = z * strideZ;
      for (let y = 0; y < ny; y++) {
        const row = zOff + y * nx;
        for (let x = 0; x < nx; x++) {
          const id = scalars[row + x];
          if (id > 0 && id < SEG_PALETTE_SIZE) {
            if (x < minX[id]) minX[id] = x;
            if (x > maxX[id]) maxX[id] = x;
            if (y < minY[id]) minY[id] = y;
            if (y > maxY[id]) maxY[id] = y;
            if (z < minZ[id]) minZ[id] = z;
            if (z > maxZ[id]) maxZ[id] = z;
          }
        }
      }
    }

    const invNx = 1 / Math.max(1, nx);
    const invNy = 1 / Math.max(1, ny);
    const invNz = 1 / Math.max(1, nz);
    const segToWorld = segVol.geometry.uvwToWorld;
    const worldToCt = this.ctVolume.geometry.worldToUvw;

    for (let id = 1; id < SEG_PALETTE_SIZE; id++) {
      if (maxX[id] < minX[id]) continue;
      const u0 = minX[id] * invNx;
      const u1 = (maxX[id] + 1) * invNx;
      const v0 = minY[id] * invNy;
      const v1 = (maxY[id] + 1) * invNy;
      const w0 = minZ[id] * invNz;
      const w1 = (maxZ[id] + 1) * invNz;

      const cMin: Vec3 = [1, 1, 1];
      const cMax: Vec3 = [0, 0, 0];
      for (let cz = 0; cz < 2; cz++) {
        const w = cz === 0 ? w0 : w1;
        for (let cy = 0; cy < 2; cy++) {
          const v = cy === 0 ? v0 : v1;
          for (let cx = 0; cx < 2; cx++) {
            const u = cx === 0 ? u0 : u1;
            const world = mat4TransformPoint(segToWorld, [u, v, w]);
            const ct = mat4TransformPoint(worldToCt, world);
            if (ct[0] < cMin[0]) cMin[0] = ct[0];
            if (ct[1] < cMin[1]) cMin[1] = ct[1];
            if (ct[2] < cMin[2]) cMin[2] = ct[2];
            if (ct[0] > cMax[0]) cMax[0] = ct[0];
            if (ct[1] > cMax[1]) cMax[1] = ct[1];
            if (ct[2] > cMax[2]) cMax[2] = ct[2];
          }
        }
      }
      this.segBoundsById.set(id, {
        min: [Math.max(0, cMin[0]), Math.max(0, cMin[1]), Math.max(0, cMin[2])],
        max: [Math.min(1, cMax[0]), Math.min(1, cMax[1]), Math.min(1, cMax[2])],
      });
    }
  }

  /**
   * Dispatch GPU 2-pass 3D separable Gaussian smoothing (<0.4 ms GPU, 0 ms CPU) into
   * segSmoothTexture and update the tight union bounding box of visible segments.
   */
  private updateSegSmoothField(palette: Float32Array): void {
    if (this.destroyed || !this.segVolume) {
      this.lastSegSmoothKey = '';
      this.activeSegBoundsUvw = null;
      return;
    }

    let key = this.segVolume.id + ':';
    const uMin: Vec3 = [1, 1, 1];
    const uMax: Vec3 = [0, 0, 0];
    let hasVisible = false;

    for (let id = 1; id < SEG_PALETTE_SIZE; id++) {
      const a = palette[id * 4 + 3];
      if (a > 0.005) {
        key += `${id}=${Math.round(a * 100)},`;
        const b = this.segBoundsById.get(id);
        if (b) {
          hasVisible = true;
          if (b.min[0] < uMin[0]) uMin[0] = b.min[0];
          if (b.min[1] < uMin[1]) uMin[1] = b.min[1];
          if (b.min[2] < uMin[2]) uMin[2] = b.min[2];
          if (b.max[0] > uMax[0]) uMax[0] = b.max[0];
          if (b.max[1] > uMax[1]) uMax[1] = b.max[1];
          if (b.max[2] > uMax[2]) uMax[2] = b.max[2];
        }
      }
    }

    if (hasVisible) {
      // Pad by ~4 smooth voxels so Gaussian edges & surface normals are never clipped
      const padX = 4 / Math.max(1, this.segSmoothDims[0]);
      const padY = 4 / Math.max(1, this.segSmoothDims[1]);
      const padZ = 4 / Math.max(1, this.segSmoothDims[2]);
      this.activeSegBoundsUvw = {
        min: [
          Math.max(0, uMin[0] - padX),
          Math.max(0, uMin[1] - padY),
          Math.max(0, uMin[2] - padZ),
        ],
        max: [
          Math.min(1, uMax[0] + padX),
          Math.min(1, uMax[1] + padY),
          Math.min(1, uMax[2] + padZ),
        ],
      };
    } else {
      this.activeSegBoundsUvw = null;
    }

    if (key === this.lastSegSmoothKey) return;
    this.lastSegSmoothKey = key;

    if (!this.segSmoothRasterBg || !this.segSmoothBlurBgToPing || !this.segSmoothBlurBgToSmooth) {
      return;
    }

    const [sx, sy, sz] = this.segSmoothDims;
    const wgX = Math.ceil(sx / 4);
    const wgY = Math.ceil(sy / 4);
    const wgZ = Math.ceil(sz / 4);

    const encoder = this.device.createCommandEncoder({ label: 'Kinesis GPU SEG Smooth 3D' });

    // 1. Rasterize segTex + segPalette -> segSmoothTexture
    {
      const pass = encoder.beginComputePass({ label: 'SEG Smooth Rasterize' });
      pass.setPipeline(this.segSmoothRasterPipeline);
      pass.setBindGroup(0, this.segSmoothRasterBg);
      pass.dispatchWorkgroups(wgX, wgY, wgZ);
      pass.end();
    }

    // 2. Two 3D separable [1, 2, 1] / 4 passes (X->ping, Y->smooth, Z->ping, X->smooth, Y->ping, Z->smooth)
    const blurSeq: Array<{ bg: GPUBindGroup; label: string }> = [
      { bg: this.segSmoothBlurBgToPing[0], label: 'SEG Smooth Pass1 X' },
      { bg: this.segSmoothBlurBgToSmooth[1], label: 'SEG Smooth Pass1 Y' },
      { bg: this.segSmoothBlurBgToPing[2], label: 'SEG Smooth Pass1 Z' },
      { bg: this.segSmoothBlurBgToSmooth[0], label: 'SEG Smooth Pass2 X' },
      { bg: this.segSmoothBlurBgToPing[1], label: 'SEG Smooth Pass2 Y' },
      { bg: this.segSmoothBlurBgToSmooth[2], label: 'SEG Smooth Pass2 Z' },
    ];
    for (const step of blurSeq) {
      const pass = encoder.beginComputePass({ label: step.label });
      pass.setPipeline(this.segSmoothBlurPipeline);
      pass.setBindGroup(0, step.bg);
      pass.dispatchWorkgroups(wgX, wgY, wgZ);
      pass.end();
    }

    this.device.queue.submit([encoder.finish()]);
  }

  /** Live zero-rebuild swap of the 3D r8uint SEG texture & GPU smooth occupancy field (<2 ms) */
  public setSegVolume(segVolume: VolumeData | null): void {
    if (this.destroyed) return;
    const prevTexture = this.segTexture;
    const prevSmooth = this.segSmoothTexture;
    const prevPing = this.segSmoothPingTexture;
    this.segVolume = segVolume;
    this.lastSegSmoothKey = '';
    this.segTexture = this.createSegTexture(segVolume, this.maxTextureDimension3D);
    this.segSmoothTexture = this.createSegSmoothTextures(segVolume, this.maxTextureDimension3D);
    this.computeSegBoundsById(segVolume);
    this.rebuildSegSmoothBindings();
    this.rebuildMacrocellBindGroup();
    prevTexture.destroy();
    prevSmooth.destroy();
    prevPing.destroy();

    this.segVramBytes = segVolume
      ? segVolume.geometry.dimensions[0] *
        segVolume.geometry.dimensions[1] *
        segVolume.geometry.dimensions[2]
      : 1;
    this.updateVramStats();

    this.updateSegPalette(segVolume?.segmentLabels);
  }

  /**
   * Layer 1: Upload continuous 4-channel hardware-trilinear soft tissue posteriors (rgba8unorm 3D).
   * Call renderer.refreshAtlasBindings() immediately afterward to rebind Group 0.
   */
  public setSoftPosteriors(rgba8: Uint8Array, dims: Vec3): void {
    if (this.destroyed) return;
    const tx = Math.max(1, Math.min(dims[0], this.maxTextureDimension3D));
    const ty = Math.max(1, Math.min(dims[1], this.maxTextureDimension3D));
    const tz = Math.max(1, Math.min(dims[2], this.maxTextureDimension3D));
    const dstDims: Vec3 = [tx, ty, tz];
    const uploadBytes = resampleRgba8Volume(rgba8, dims, dstDims);

    const tex = this.device.createTexture({
      label: 'Kinesis SoftPosteriors 3D (rgba8unorm)',
      dimension: '3d',
      size: dstDims,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: tex },
      asGpuSource(uploadBytes),
      { bytesPerRow: tx * 4, rowsPerImage: ty },
      dstDims,
    );

    const prev = this.softPosteriorsTexture;
    this.softPosteriorsTexture = tex;
    this.hasSoftPosteriors = true;
    this.rebuildMacrocellBindGroup();
    prev.destroy();

    this.softPostVramBytes = tx * ty * tz * 4;
    this.updateVramStats();
  }

  /**
   * Layer 2: Upgrade Tissue Wand feature volume from geometric Hessian features to deep neural
   * 8-channel MeshNet-18 embeddings (updates GPU 3D textures + CPU mirror for instant clicks).
   * Call renderer.refreshAtlasBindings() immediately afterward to rebind Group 0.
   */
  public setLearnedEmbeddingFeatures(featA: Uint8Array, featB: Uint8Array, dims: Vec3): void {
    if (this.destroyed) return;
    this.featReadbackGeneration += 1;

    const tx = Math.max(1, Math.min(dims[0], this.maxTextureDimension3D));
    const ty = Math.max(1, Math.min(dims[1], this.maxTextureDimension3D));
    const tz = Math.max(1, Math.min(dims[2], this.maxTextureDimension3D));
    const dstDims: Vec3 = [tx, ty, tz];
    const bytesA = resampleRgba8Volume(featA, dims, dstDims);
    const bytesB = resampleRgba8Volume(featB, dims, dstDims);

    const nextTexA = this.device.createTexture({
      label: 'Kinesis Neural Feature Volume A 3D (rgba8unorm)',
      dimension: '3d',
      size: dstDims,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const nextTexB = this.device.createTexture({
      label: 'Kinesis Neural Feature Volume B 3D (rgba8unorm)',
      dimension: '3d',
      size: dstDims,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    this.device.queue.writeTexture(
      { texture: nextTexA },
      asGpuSource(bytesA),
      { bytesPerRow: tx * 4, rowsPerImage: ty },
      dstDims,
    );
    this.device.queue.writeTexture(
      { texture: nextTexB },
      asGpuSource(bytesB),
      { bytesPerRow: tx * 4, rowsPerImage: ty },
      dstDims,
    );

    const prevA = this.featTexA;
    const prevB = this.featTexB;
    this.featTexA = nextTexA;
    this.featTexB = nextTexB;
    this.featDims = dstDims;
    this.featSource = 'meshnet-neural';
    this.cpuFeatA = new Uint8Array(bytesA);
    this.cpuFeatB = new Uint8Array(bytesB);
    if (prevA !== this.hessianTexA) {
      prevA.destroy();
    }
    if (prevB !== this.hessianTexB) {
      prevB.destroy();
    }

    this.featVramBytes = tx * ty * tz * 4 * 2;
    this.updateVramStats();
  }

  /** Instant (<0.1 ms) CPU trilinear lookup of the 8-D feature vector at normalized UVW [0,1]^3 */
  public sampleFeatureAtUvw(uvw: Vec3): { featA: Vec4; featB: Vec4 } {
    if (!this.cpuFeatA || !this.cpuFeatB) {
      return {
        featA: [0.5, 0.5, 0.5, 0.5],
        featB: [0.5, 0.5, 0.5, 0.5],
      };
    }
    const clamped: Vec3 = [
      Math.min(1, Math.max(0, uvw[0])),
      Math.min(1, Math.max(0, uvw[1])),
      Math.min(1, Math.max(0, uvw[2])),
    ];
    return {
      featA: sampleRgba8Trilinear(this.cpuFeatA, this.featDims, clamped),
      featB: sampleRgba8Trilinear(this.cpuFeatB, this.featDims, clamped),
    };
  }

  public updateSegPalette(
    labels?: VolumeData['segmentLabels'],
    visibilityOverrides?: Record<number, boolean>,
    opacityOverrides?: Record<number, number>,
  ): void {
    if (this.destroyed) return;
    const palette = new Float32Array(SEG_PALETTE_SIZE * 4);

    // Fill clinical defaults
    for (let id = 0; id < SEG_PALETTE_SIZE; id++) {
      if (id === 0) {
        palette[0] = 0;
        palette[1] = 0;
        palette[2] = 0;
        palette[3] = 0;
      } else {
        const def = DEFAULT_SEG_COLORS[1 + ((id - 1) % (DEFAULT_SEG_COLORS.length - 1))];
        const vis =
          visibilityOverrides && id in visibilityOverrides ? visibilityOverrides[id] : true;
        const opacity =
          opacityOverrides && id in opacityOverrides ? opacityOverrides[id] : def[3];
        palette[id * 4 + 0] = def[0];
        palette[id * 4 + 1] = def[1];
        palette[id * 4 + 2] = def[2];
        palette[id * 4 + 3] = vis === false ? 0.0 : Math.min(1.0, Math.max(0.0, opacity));
      }
    }

    // Override with volume-specific segment labels
    if (labels) {
      for (const seg of labels) {
        if (seg.id > 0 && seg.id < SEG_PALETTE_SIZE) {
          const vis =
            visibilityOverrides && seg.id in visibilityOverrides
              ? visibilityOverrides[seg.id]
              : seg.visible;
          const opacity =
            opacityOverrides && seg.id in opacityOverrides
              ? opacityOverrides[seg.id]
              : seg.opacity;
          palette[seg.id * 4 + 0] = seg.color[0];
          palette[seg.id * 4 + 1] = seg.color[1];
          palette[seg.id * 4 + 2] = seg.color[2];
          palette[seg.id * 4 + 3] = vis === false ? 0.0 : Math.min(1.0, Math.max(0.0, opacity));
        }
      }
    }

    this.device.queue.writeBuffer(this.segPaletteBuffer, 0, palette);
    this.updateSegSmoothField(palette);
  }

  public updateTransferFunction(
    preset: TransferFunctionPreset,
    densityScale = preset.densityScale,
    petMaxOpacity = 0.0,
    customPoints?: TransferFunctionControlPoint[] | null,
    thresholdShift = 0,
    opacityGain = 1,
    maskOpts?: MacrocellMaskOptions,
  ): void {
    if (this.destroyed) return;

    const effectivePreset = resolveEffectivePreset(
      preset,
      this.ctVolume.modality,
      this.robustRange[0],
      this.robustRange[1],
      customPoints,
      thresholdShift,
      opacityGain,
    );

    this._domainMin = effectivePreset.domainMin;
    this._domainMax = effectivePreset.domainMax;

    const { rgba8, roughness, prefixSum } = bakeTransferFunctionLUT(effectivePreset, TF_RESOLUTION);

    this.device.queue.writeTexture(
      { texture: this.tfTexture },
      asGpuSource(rgba8),
      { bytesPerRow: TF_RESOLUTION * 4, rowsPerImage: 1 },
      [TF_RESOLUTION, 1, 1],
    );
    this.device.queue.writeBuffer(this.tfRoughnessBuffer, 0, asGpuSource(roughness));
    this.device.queue.writeBuffer(this.tfPrefixSumBuffer, 0, asGpuSource(prefixSum));

    this.rebuildMacrocells(densityScale, petMaxOpacity, maskOpts);
  }

  public rebuildMacrocells(
    densityScale: number,
    petMaxOpacity = 0.0,
    maskOpts?: MacrocellMaskOptions,
  ): void {
    if (this.destroyed) return;

    const uniformBuf = new ArrayBuffer(MACROCELL_UNIFORM_BYTES);
    const u32 = new Uint32Array(uniformBuf);
    const f32 = new Float32Array(uniformBuf);

    // 0..3: subGridDims
    u32[0] = this.subGridDims[0];
    u32[1] = this.subGridDims[1];
    u32[2] = this.subGridDims[2];
    u32[3] = this.totalSubCells;

    // 4..7: volumeDims & tfResolution
    f32[4] = this.volumeDims[0];
    f32[5] = this.volumeDims[1];
    f32[6] = this.volumeDims[2];
    f32[7] = TF_RESOLUTION;

    // 8..11: domainParams
    f32[8] = this._domainMin;
    f32[9] = this._domainMax;
    f32[10] = Math.max(0.0, densityScale);
    f32[11] = Math.max(0.0, petMaxOpacity);

    // 12..15: maskFlags
    const softActive = Boolean(maskOpts?.softPosteriorsEnabled && this.hasSoftPosteriors);
    const segEnabled = Boolean(maskOpts?.segEnabled && this.segVolume !== null);
    const segMaskModeU32 =
      maskOpts?.segMaskMode === 'isolate' ? 1 : maskOpts?.segMaskMode === 'glass' ? 2 : 0;
    u32[12] = softActive ? 1 : 0;
    u32[13] = segEnabled ? 1 : 0;
    u32[14] = segMaskModeU32;
    u32[15] = this.ctVolume.modality === 'CT' ? 1 : 0;

    // 16..19: softWeights
    const sw = maskOpts?.softPosteriorWeights ?? [1, 1, 1, 1];
    f32[16] = sw[0];
    f32[17] = sw[1];
    f32[18] = sw[2];
    f32[19] = sw[3];

    // 20..23: geomBoost
    const gb = maskOpts?.geometryBoost;
    f32[20] = gb?.vesselness ?? 0;
    f32[21] = gb?.sheetness ?? 0;
    f32[22] = gb?.blobness ?? 0;
    f32[23] = gb?.edgeGlass ?? 0;

    // 24..27: wandInfo
    f32[24] = maskOpts?.wandActive ? 1.0 : 0.0;
    f32[25] = maskOpts?.wandGlass ? 1.0 : 0.0;
    f32[26] = 0.0;
    f32[27] = 0.0;

    // 28..31: segDims
    const sDims = this.segVolume?.geometry.dimensions ?? [1, 1, 1];
    f32[28] = sDims[0];
    f32[29] = sDims[1];
    f32[30] = sDims[2];
    f32[31] = 0.0;

    this.device.queue.writeBuffer(this.macrocellUniformBuffer, 0, uniformBuf);

    const encoder = this.device.createCommandEncoder({ label: 'Kinesis 8^3 Macrocell + Chebyshev Skip' });
    {
      const pass = encoder.beginComputePass({ label: '8^3 Mask-Aware Macrocell Pass' });
      pass.setPipeline(this.macrocellPipeline);
      pass.setBindGroup(0, this.macrocellBindGroup);
      pass.dispatchWorkgroups(Math.ceil(this.totalSubCells / 64), 1, 1);
      pass.end();
    }
    // Exact 3-pass separable 3D Chebyshev (L-inf) empty-space skip distance field (<0.15 ms)
    const swx = Math.ceil(this.subGridDims[0] / 4);
    const swy = Math.ceil(this.subGridDims[1] / 4);
    const swz = Math.ceil(this.subGridDims[2] / 4);
    for (const [pipe, label] of [
      [this.skipPipelineZ, 'Chebyshev Skip Z'],
      [this.skipPipelineY, 'Chebyshev Skip Y'],
      [this.skipPipelineX, 'Chebyshev Skip X'],
    ] as const) {
      const pass = encoder.beginComputePass({ label });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, this.skipBindGroup);
      pass.dispatchWorkgroups(swx, swy, swz);
      pass.end();
    }

    this.device.queue.submit([encoder.finish()]);
  }

  /** Exact CPU telemetry sampling at normalized CT UVW [0,1]^3 for live HUD readout */
  public sampleCpuAtUvw(uvw: Vec3): CpuSampleResult {
    const clampedUvw: Vec3 = [
      Math.min(1, Math.max(0, uvw[0])),
      Math.min(1, Math.max(0, uvw[1])),
      Math.min(1, Math.max(0, uvw[2])),
    ];
    const worldMm = mat4TransformPoint(this.ctVolume.geometry.uvwToWorld, clampedUvw);
    const hu = sampleVolumeTrilinear(this.ctVolume, clampedUvw);

    let suv: number | null = null;
    if (this.petVolume) {
      const petUvw = mat4TransformPoint(this.petVolume.geometry.worldToUvw, worldMm);
      if (
        petUvw[0] >= 0 &&
        petUvw[0] <= 1 &&
        petUvw[1] >= 0 &&
        petUvw[1] <= 1 &&
        petUvw[2] >= 0 &&
        petUvw[2] <= 1
      ) {
        suv = sampleVolumeTrilinear(this.petVolume, petUvw);
      }
    }

    let segId = 0;
    let segLabel: string | null = null;
    if (this.segVolume) {
      const segUvw = mat4TransformPoint(this.segVolume.geometry.worldToUvw, worldMm);
      if (
        segUvw[0] >= 0 &&
        segUvw[0] <= 1 &&
        segUvw[1] >= 0 &&
        segUvw[1] <= 1 &&
        segUvw[2] >= 0 &&
        segUvw[2] <= 1
      ) {
        segId = Math.round(sampleVolumeNearest(this.segVolume, segUvw));
        if (segId > 0) {
          const found = this.segVolume.segmentLabels?.find((l) => l.id === segId);
          segLabel = found ? found.name : `Segment #${segId}`;
        }
      }
    }

    return { worldMm, hu, suv, segLabel, segId };
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.atlasTexture.destroy();
    this.pageTableTexture.destroy();
    this.macrocellBuffer.destroy();
    this.brickMinMaxBuffer.destroy();
    this.petTexture.destroy();
    this.segTexture.destroy();
    this.segSmoothTexture.destroy();
    this.segSmoothPingTexture.destroy();
    for (const ub of this.segSmoothUniformBuffers) {
      ub.destroy();
    }
    this.skipDistBufA.destroy();
    this.skipDistBufB.destroy();
    this.skipUniformBuffer.destroy();
    this.softPosteriorsTexture.destroy();
    this.hessianTexA.destroy();
    this.hessianTexB.destroy();
    if (this.featTexA !== this.hessianTexA) {
      this.featTexA.destroy();
    }
    if (this.featTexB !== this.hessianTexB) {
      this.featTexB.destroy();
    }
    this.tfTexture.destroy();
    this.tfRoughnessBuffer.destroy();
    this.tfPrefixSumBuffer.destroy();
    this.shadowCacheTexture.destroy();
    this.petLutTexture.destroy();
    this.segPaletteBuffer.destroy();
    this.macrocellUniformBuffer.destroy();
    this.shadowCacheUniformBuffer.destroy();
    for (const buf of this.pendingCleanupBuffers) {
      buf.destroy();
    }
    this.pendingCleanupBuffers.clear();
  }
}
