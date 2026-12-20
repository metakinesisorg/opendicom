/**
 * Kinesis DICOM — Interactive WebGPU Volumetric Path Trace + SVGF Renderer
 *
 * Orchestrates:
 *  - Progressive Monte Carlo Volumetric Path Tracer / DVR / MIP compute pass
 *  - 3-pass edge-stopping à-trous SVGF wavelet denoiser (step = 1, 2, 4, tapering to unbiased at 24 spp)
 *  - ACES Filmic HDR tonemap + vignette + linear-to-sRGB swapchain presentation
 *  - Smooth pointer orbit / pan / zoom / double-click reset + ResizeObserver safety
 */

import {
  mat4Identity,
  mat4Multiply,
  vec3Add,
  vec3Cross,
  vec3Dot,
  vec3Normalize,
  vec3Scale,
  vec3Sub,
} from '../core/math';
import { getPresetById } from '../core/transferFunctions';
import type {
  ClipBox,
  FrameTelemetry,
  GeometryBoostParams,
  RenderParams,
  TissueWandParams,
  TransferFunctionControlPoint,
  Vec3,
  Vec4,
} from '../core/types';
import { createBlueNoiseTexture } from '../gpu/blueNoise';
import { BrickAtlasGPU, TF_RESOLUTION, type MacrocellMaskOptions } from '../gpu/brickAtlas';
import { getPerformanceProfile, type PerformanceProfile } from '../gpu/mobileProfile';
import type { WebGPUContext } from '../gpu/webgpuContext';
import pathTraceShaderSource from '../shaders/pathtrace.wgsl?raw';
import svgfShaderSource from '../shaders/svgf.wgsl?raw';
import svgfF16ShaderSource from '../shaders/svgf_f16.wgsl?raw';

const PATHTRACE_UNIFORM_BYTES = 816; // 204 x 32-bit words, 16-byte aligned
const SVGF_UNIFORM_BYTES = 48; // 12 x 32-bit words, 16-byte aligned
const SVGF_SAMPLE_CUTOFF = 24;
const ATROUS_STEPS = [1, 2, 4] as const;
const INTERACTIVE_SETTLE_MS = 180;
const SLAB_HALF_WIDTH_UVW = 0.14;

export type CameraViewPreset =
  | 'anterior'
  | 'posterior'
  | 'left'
  | 'right'
  | 'superior'
  | 'inferior'
  | 'isometric';

export interface CameraState {
  yaw: number;
  pitch: number;
  distance: number;
  panOffset: Vec3;
  fovYDeg: number;
}

function cloneTfPoints(
  pts: TransferFunctionControlPoint[] | null | undefined,
): TransferFunctionControlPoint[] | null {
  if (!pts || pts.length === 0) return null;
  return pts.map((pt) => ({
    scalar: pt.scalar,
    color: [pt.color[0], pt.color[1], pt.color[2]] as Vec3,
    opacity: pt.opacity,
    roughness: pt.roughness,
  }));
}

function cloneGeometryBoost(g?: GeometryBoostParams | null): GeometryBoostParams {
  if (!g) {
    return { vesselness: 0, sheetness: 0, blobness: 0, edgeGlass: 0 };
  }
  return {
    vesselness: g.vesselness,
    sheetness: g.sheetness,
    blobness: g.blobness,
    edgeGlass: g.edgeGlass,
  };
}

function cloneWandParams(w?: TissueWandParams | null): TissueWandParams {
  if (!w) {
    return {
      enabled: false,
      hasPositive: false,
      hasNegative: false,
      specificity: 0.5,
      glassContext: true,
      positiveFeatA: [0.5, 0.5, 0.5, 0.5],
      positiveFeatB: [0.5, 0.5, 0.5, 0.5],
      negativeFeatA: [0.5, 0.5, 0.5, 0.5],
      negativeFeatB: [0.5, 0.5, 0.5, 0.5],
      positiveUvw: null,
      negativeUvw: null,
    };
  }
  return {
    enabled: w.enabled,
    hasPositive: w.hasPositive,
    hasNegative: w.hasNegative,
    specificity: w.specificity,
    glassContext: w.glassContext,
    positiveFeatA: [w.positiveFeatA[0], w.positiveFeatA[1], w.positiveFeatA[2], w.positiveFeatA[3]],
    positiveFeatB: [w.positiveFeatB[0], w.positiveFeatB[1], w.positiveFeatB[2], w.positiveFeatB[3]],
    negativeFeatA: [w.negativeFeatA[0], w.negativeFeatA[1], w.negativeFeatA[2], w.negativeFeatA[3]],
    negativeFeatB: [w.negativeFeatB[0], w.negativeFeatB[1], w.negativeFeatB[2], w.negativeFeatB[3]],
    positiveUvw: w.positiveUvw ? [w.positiveUvw[0], w.positiveUvw[1], w.positiveUvw[2]] : null,
    negativeUvw: w.negativeUvw ? [w.negativeUvw[0], w.negativeUvw[1], w.negativeUvw[2]] : null,
  };
}

function cloneParams(p: RenderParams): RenderParams {
  const sw = p.softPosteriorWeights;
  return {
    ...p,
    segMaskMode: p.segMaskMode ?? 'overlay',
    segOrganOpacity: { ...(p.segOrganOpacity ?? {}) },
    cutawayMode: p.cutawayMode ?? 'none',
    cutPlaneShading: p.cutPlaneShading ?? true,
    tfThresholdShift: p.tfThresholdShift ?? 0,
    tfOpacityGain: p.tfOpacityGain ?? 1,
    customTfPoints: cloneTfPoints(p.customTfPoints),
    segVisibility: { ...(p.segVisibility ?? {}) },
    softPosteriorsEnabled: p.softPosteriorsEnabled ?? false,
    softPosteriorWeights: sw ? [sw[0], sw[1], sw[2], sw[3]] : [1, 1, 1, 1],
    geometryBoost: cloneGeometryBoost(p.geometryBoost),
    wand: cloneWandParams(p.wand),
    clipBox: {
      min: [p.clipBox.min[0], p.clipBox.min[1], p.clipBox.min[2]],
      max: [p.clipBox.max[0], p.clipBox.max[1], p.clipBox.max[2]],
    },
    mprCrosshairUvw: [p.mprCrosshairUvw[0], p.mprCrosshairUvw[1], p.mprCrosshairUvw[2]],
  };
}

function vec3Equal(a: Vec3, b: Vec3, eps = 1e-6): boolean {
  return (
    Math.abs(a[0] - b[0]) <= eps &&
    Math.abs(a[1] - b[1]) <= eps &&
    Math.abs(a[2] - b[2]) <= eps
  );
}

function vec4Equal(a: Vec4, b: Vec4, eps = 1e-5): boolean {
  return (
    Math.abs(a[0] - b[0]) <= eps &&
    Math.abs(a[1] - b[1]) <= eps &&
    Math.abs(a[2] - b[2]) <= eps &&
    Math.abs(a[3] - b[3]) <= eps
  );
}

function geometryBoostEqual(a: GeometryBoostParams, b: GeometryBoostParams): boolean {
  return (
    Math.abs(a.vesselness - b.vesselness) <= 1e-5 &&
    Math.abs(a.sheetness - b.sheetness) <= 1e-5 &&
    Math.abs(a.blobness - b.blobness) <= 1e-5 &&
    Math.abs(a.edgeGlass - b.edgeGlass) <= 1e-5
  );
}

function wandParamsEqual(a: TissueWandParams, b: TissueWandParams): boolean {
  return (
    a.enabled === b.enabled &&
    a.hasPositive === b.hasPositive &&
    a.hasNegative === b.hasNegative &&
    a.glassContext === b.glassContext &&
    Math.abs(a.specificity - b.specificity) <= 1e-5 &&
    vec4Equal(a.positiveFeatA, b.positiveFeatA) &&
    vec4Equal(a.positiveFeatB, b.positiveFeatB) &&
    vec4Equal(a.negativeFeatA, b.negativeFeatA) &&
    vec4Equal(a.negativeFeatB, b.negativeFeatB)
  );
}

function tfPointsEqual(
  a: TransferFunctionControlPoint[] | null,
  b: TransferFunctionControlPoint[] | null,
): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const pa = a[i];
    const pb = b[i];
    if (
      Math.abs(pa.scalar - pb.scalar) > 1e-5 ||
      Math.abs(pa.opacity - pb.opacity) > 1e-5 ||
      Math.abs((pa.roughness ?? 0.4) - (pb.roughness ?? 0.4)) > 1e-5 ||
      !vec3Equal(pa.color, pb.color, 1e-4)
    ) {
      return false;
    }
  }
  return true;
}

function segVisibilityEqual(
  a: Record<number, boolean>,
  b: Record<number, boolean>,
): boolean {
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) return false;
  for (const k of keysA) {
    const id = Number(k);
    if (a[id] !== b[id]) return false;
  }
  return true;
}

function segOrganOpacityEqual(
  a: Record<number, number>,
  b: Record<number, number>,
): boolean {
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) return false;
  for (const k of keysA) {
    const id = Number(k);
    if (!(id in b) || Math.abs(a[id] - b[id]) > 1e-5) return false;
  }
  return true;
}

function isClipBoxActive(clipBox: ClipBox): boolean {
  return (
    clipBox.min[0] > 0.001 ||
    clipBox.min[1] > 0.001 ||
    clipBox.min[2] > 0.001 ||
    clipBox.max[0] < 0.999 ||
    clipBox.max[1] < 0.999 ||
    clipBox.max[2] < 0.999
  );
}

export class PathTraceRenderer {
  private readonly ctx: WebGPUContext;
  private readonly device: GPUDevice;
  private readonly canvas: HTMLCanvasElement;
  private readonly canvasContext: GPUCanvasContext;
  private readonly encodeSrgb: boolean;

  private atlas: BrickAtlasGPU;
  private params: RenderParams;

  // Pipelines & Layouts (WGSL override-specialized path trace variants cached lazily)
  private readonly ptAtlasBgl: GPUBindGroupLayout;
  private readonly ptFrameBgl: GPUBindGroupLayout;
  private readonly ptModule: GPUShaderModule;
  private readonly ptPipelineLayout: GPUPipelineLayout;
  private readonly ptPipelines = new Map<string, GPUComputePipeline>();

  private readonly svgfBgl: GPUBindGroupLayout;
  private readonly svgfPipeline: GPUComputePipeline;

  private readonly tonemapBgl: GPUBindGroupLayout;
  private readonly tonemapPipeline: GPURenderPipeline;

  // Uniform Buffers
  private readonly ptUniformBuffer: GPUBuffer;
  private readonly ptUniformArrayBuffer = new ArrayBuffer(PATHTRACE_UNIFORM_BYTES);
  private readonly ptUniformF32 = new Float32Array(this.ptUniformArrayBuffer);
  private readonly ptUniformU32 = new Uint32Array(this.ptUniformArrayBuffer);

  private readonly svgfUniformBuffers: [GPUBuffer, GPUBuffer, GPUBuffer];
  private readonly tonemapUniformBuffer: GPUBuffer;

  // Blue-Noise Texture & Atlas Bind Group
  private readonly blueNoiseTex: GPUTexture;
  private ptAtlasBindGroup!: GPUBindGroup;
  private ctUvwToPetUvw: Float32Array = mat4Identity();
  private ctUvwToSegUvw: Float32Array = mat4Identity();

  // Resolution-dependent Ping-Pong Targets & Bind Groups
  private width = 1;
  private height = 1;
  private activeWidth = 1;
  private activeHeight = 1;
  private accumTexA: GPUTexture | null = null;
  private accumTexB: GPUTexture | null = null;
  private gbufTexA: GPUTexture | null = null;
  private gbufTexB: GPUTexture | null = null;
  private albedoTex: GPUTexture | null = null;
  private denoiseTexA: GPUTexture | null = null;
  private denoiseTexB: GPUTexture | null = null;

  private ptFrameBindGroupWriteA: GPUBindGroup | null = null;
  private ptFrameBindGroupWriteB: GPUBindGroup | null = null;

  private svgfPass0FromA: GPUBindGroup | null = null;
  private svgfPass0FromB: GPUBindGroup | null = null;
  private svgfPass1AtoB_GbufA: GPUBindGroup | null = null;
  private svgfPass1AtoB_GbufB: GPUBindGroup | null = null;
  private svgfPass2BtoA_GbufA: GPUBindGroup | null = null;
  private svgfPass2BtoA_GbufB: GPUBindGroup | null = null;

  private tonemapBgDenoiseA: GPUBindGroup | null = null;
  private tonemapBgDenoiseB: GPUBindGroup | null = null;
  private tonemapBgAccumA: GPUBindGroup | null = null;
  private tonemapBgAccumB: GPUBindGroup | null = null;

  // Adaptive Mobile/Desktop Performance Profile & Closed-Loop DRS State
  private perfProfile: PerformanceProfile;
  private dynamicInteractiveScale: number;
  private lastDrsUpdateMs = 0;
  private lastShadowBuildMs = 0;

  // Progressive Accumulation, Temporal Reprojection & 3D Shadow Cache State
  private sampleCount = 0;
  private frameIndex = 0;
  private latestAccumIsA = true;
  private needsPresent = true;
  private prevViewProj: Float32Array = mat4Identity();
  private prevActiveWidth = 1;
  private prevActiveHeight = 1;
  private hasValidHistory = false;
  private allowTemporalReproj = false;
  private shadowCacheDirty = true;
  private lastShadowKeyDir: Vec3 = [0, 0, 1];
  private lastShadowOctantMask = -1;
  private lastShadowHalfAxis = -1;

  // Camera State (LPS patient space, +Z Superior, -Y Anterior)
  private camera: CameraState = {
    yaw: 0.32,
    pitch: 0.14,
    distance: 600,
    panOffset: [0, 0, 0],
    fovYDeg: 38,
  };

  // Pointer Drag, Multi-Touch & Dynamic Interactive Scaling State
  private activePointers = new Map<number, { x: number; y: number }>();
  private activePointerId: number | null = null;
  private dragMode: 'orbit' | 'pan' | 'pinch' | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private lastPinchDist = 0;
  private lastPinchMidX = 0;
  private lastPinchMidY = 0;
  private tapStartX = 0;
  private tapStartY = 0;
  private tapStartMs = 0;
  private tapMoved = false;
  private lastTapMs = 0;
  private lastTapX = 0;
  private lastTapY = 0;
  private lastInteractionMs = -1000;

  // ResizeObserver & Animation Loop
  private resizeObserver: ResizeObserver | null = null;
  private rafId: number | null = null;
  private lastFrameTime = performance.now();
  private smoothedFps = 60;
  private smoothedFrameMs = 16.6;
  private destroyed = false;
  private pendingSnapshotResolve: ((dataUrl: string) => void) | null = null;

  constructor(
    ctx: WebGPUContext,
    canvas: HTMLCanvasElement,
    atlas: BrickAtlasGPU,
    initialParams: RenderParams,
  ) {
    this.ctx = ctx;
    this.device = ctx.device;
    this.canvas = canvas;
    this.atlas = atlas;
    this.params = cloneParams(initialParams);
    this.encodeSrgb = !ctx.preferredFormat.endsWith('-srgb');
    this.perfProfile = getPerformanceProfile(ctx.maxStorageBufferBindingSize);
    this.dynamicInteractiveScale = this.perfProfile.initialInteractiveScale;

    const gpuCtx = canvas.getContext('webgpu');
    if (!gpuCtx) {
      throw new Error('Failed to acquire WebGPU canvas rendering context.');
    }
    this.canvasContext = gpuCtx;
    this.canvasContext.configure({
      device: this.device,
      format: ctx.preferredFormat,
      alphaMode: 'opaque',
    });

    // 1. Path Tracer Compute Pipeline & Explicit Layouts
    const ptModule = this.device.createShaderModule({
      label: 'Kinesis PathTrace WGSL Module',
      code: pathTraceShaderSource,
    });

    this.ptAtlasBgl = this.device.createBindGroupLayout({
      label: 'PathTrace Atlas BGL (Group 0)',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint', viewDimension: '3d' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'uint', viewDimension: '3d' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 10, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 11, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 12, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 13, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 14, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 15, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 16, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 17, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
      ],
    });

    this.ptFrameBgl = this.device.createBindGroupLayout({
      label: 'PathTrace Frame BGL (Group 1)',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float', viewDimension: '2d' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
        },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
        },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      ],
    });

    this.ptModule = ptModule;
    this.ptPipelineLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.ptAtlasBgl, this.ptFrameBgl],
    });
    // Pre-warm the exact specialized pipeline for initial params
    this.getActivePtPipeline();

    // 2. SVGF Denoiser Compute Pipeline (native shader-f16 fast path when supported) & Tonemap Render Pipeline
    const svgfModule = this.device.createShaderModule({
      label: 'Kinesis SVGF & Tonemap WGSL Module',
      code: svgfShaderSource,
    });
    const svgfComputeModule = this.ctx.supportsF16
      ? this.device.createShaderModule({
          label: 'Kinesis SVGF FP16 Compute WGSL Module',
          code: svgfF16ShaderSource,
        })
      : svgfModule;

    this.svgfBgl = this.device.createBindGroupLayout({
      label: 'SVGF Atrous BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
        },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
      ],
    });

    this.svgfPipeline = this.device.createComputePipeline({
      label: this.ctx.supportsF16 ? 'Kinesis SVGF Atrous Pipeline (f16)' : 'Kinesis SVGF Atrous Pipeline (f32)',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.svgfBgl] }),
      compute: {
        module: svgfComputeModule,
        entryPoint: 'atrousMain',
      },
    });

    this.tonemapBgl = this.device.createBindGroupLayout({
      label: 'Tonemap Fullscreen BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
      ],
    });

    this.tonemapPipeline = this.device.createRenderPipeline({
      label: 'Kinesis ACES Filmic Tonemap Pipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.tonemapBgl] }),
      vertex: {
        module: svgfModule,
        entryPoint: 'vsFullscreen',
      },
      fragment: {
        module: svgfModule,
        entryPoint: 'fsTonemap',
        targets: [{ format: ctx.preferredFormat }],
      },
      primitive: {
        topology: 'triangle-list',
      },
    });

    // 3. Allocate Blue-Noise Texture & Uniform Buffers
    this.blueNoiseTex = createBlueNoiseTexture(this.device);
    this.ptUniformBuffer = this.device.createBuffer({
      label: 'PathTrace Uniform Buffer',
      size: PATHTRACE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.svgfUniformBuffers = [
      this.createSvgfUniformBuffer('SVGF Pass 0 Uniforms'),
      this.createSvgfUniformBuffer('SVGF Pass 1 Uniforms'),
      this.createSvgfUniformBuffer('SVGF Pass 2 Uniforms'),
    ];
    this.tonemapUniformBuffer = this.createSvgfUniformBuffer('Tonemap Uniforms');

    // 4. Bind Atlas, Sync Preset, SEG Visibility/Opacity & Macrocells, Fit Camera, Attach Input & ResizeObserver
    this.rebuildAtlasBindings();
    this.atlas.updateSegPalette(
      this.atlas.segVolume?.segmentLabels,
      this.params.segVisibility,
      this.params.segOrganOpacity,
    );
    this.syncTransferFunctionAndMacrocells(true);
    this.resetCamera();
    this.resize();
    this.attachEvents();
  }

  private createSvgfUniformBuffer(label: string): GPUBuffer {
    return this.device.createBuffer({
      label,
      size: SVGF_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  private computePetMaxOpacity(): number {
    if (!this.params.petEnabled || !this.atlas.petVolume || this.params.petOpacity <= 1e-4) {
      return 0.0;
    }
    // Small positive majorant keeps air/lung bricks active for PET SUV emission integration
    return Math.max(0.012, this.params.petOpacity * 0.025);
  }

  private buildMacrocellMaskOptions(): MacrocellMaskOptions {
    return {
      softPosteriorsEnabled: this.params.softPosteriorsEnabled,
      softPosteriorWeights: this.params.softPosteriorWeights,
      segEnabled: this.params.segEnabled,
      segMaskMode: this.params.segMaskMode,
      wandActive: this.params.wand.enabled && this.params.wand.hasPositive,
      wandGlass: this.params.wand.glassContext,
      geometryBoost: this.params.geometryBoost,
    };
  }

  private syncTransferFunctionAndMacrocells(uploadTf: boolean): void {
    const petMax = this.computePetMaxOpacity();
    const maskOpts = this.buildMacrocellMaskOptions();
    if (uploadTf) {
      const preset = getPresetById(this.params.presetId);
      this.atlas.updateTransferFunction(
        preset,
        this.params.densityScale,
        petMax,
        this.params.customTfPoints,
        this.params.tfThresholdShift,
        this.params.tfOpacityGain,
        maskOpts,
      );
    } else {
      this.atlas.rebuildMacrocells(this.params.densityScale, petMax, maskOpts);
    }
    this.shadowCacheDirty = true;
  }

  private getActivePtPipeline(): GPUComputePipeline {
    const renderModeU32 =
      this.params.renderMode === 'dvr' ? 1 : this.params.renderMode === 'mip' ? 2 : 0;
    const hasPet = this.params.petEnabled && this.atlas.petVolume !== null ? 1 : 0;
    const hasSeg = this.params.segEnabled && this.atlas.segVolume !== null ? 1 : 0;
    const hasCutaway = this.params.cutawayMode !== 'none' ? 1 : 0;
    const gb = this.params.geometryBoost;
    const hasSpectra =
      (this.params.softPosteriorsEnabled && this.atlas.hasSoftPosteriors) ||
      this.params.wand.enabled ||
      gb.vesselness > 0.01 ||
      gb.sheetness > 0.01 ||
      gb.blobness > 0.01 ||
      gb.edgeGlass > 0.01
        ? 1
        : 0;

    const key = `${renderModeU32}:${hasPet}:${hasSeg}:${hasCutaway}:${hasSpectra}`;
    let pipe = this.ptPipelines.get(key);
    if (!pipe) {
      pipe = this.device.createComputePipeline({
        label: `Kinesis Volumetric PT [${key}]`,
        layout: this.ptPipelineLayout,
        compute: {
          module: this.ptModule,
          entryPoint: 'main',
          constants: {
            SPEC_RENDER_MODE: renderModeU32,
            SPEC_HAS_PET: hasPet,
            SPEC_HAS_SEG: hasSeg,
            SPEC_HAS_CUTAWAY: hasCutaway,
            SPEC_HAS_SPECTRA: hasSpectra,
          },
        },
      });
      this.ptPipelines.set(key, pipe);
    }
    return pipe;
  }

  private rebuildAtlasBindings(): void {
    const ctGeom = this.atlas.ctVolume.geometry;
    this.ctUvwToPetUvw = this.atlas.petVolume
      ? mat4Multiply(this.atlas.petVolume.geometry.worldToUvw, ctGeom.uvwToWorld)
      : mat4Identity();
    this.ctUvwToSegUvw = this.atlas.segVolume
      ? mat4Multiply(this.atlas.segVolume.geometry.worldToUvw, ctGeom.uvwToWorld)
      : mat4Identity();

    this.ptAtlasBindGroup = this.device.createBindGroup({
      label: 'PathTrace Atlas BindGroup (Group 0)',
      layout: this.ptAtlasBgl,
      entries: [
        { binding: 0, resource: this.atlas.atlasTexture.createView() },
        { binding: 1, resource: this.atlas.pageTableTexture.createView() },
        { binding: 2, resource: { buffer: this.atlas.macrocellBuffer } },
        { binding: 3, resource: this.atlas.tfTexture.createView() },
        { binding: 4, resource: { buffer: this.atlas.tfRoughnessBuffer } },
        { binding: 5, resource: this.atlas.petTexture.createView() },
        { binding: 6, resource: this.atlas.petLutTexture.createView() },
        { binding: 7, resource: this.atlas.segTexture.createView() },
        { binding: 8, resource: { buffer: this.atlas.segPaletteBuffer } },
        { binding: 9, resource: this.atlas.linearSampler },
        { binding: 10, resource: this.atlas.softPosteriorsTexture.createView() },
        { binding: 11, resource: this.atlas.featTexA.createView() },
        { binding: 12, resource: this.atlas.featTexB.createView() },
        { binding: 13, resource: this.atlas.hessianTexA.createView() },
        { binding: 14, resource: this.atlas.hessianTexB.createView() },
        { binding: 15, resource: this.atlas.shadowCacheTexture.createView() },
        { binding: 16, resource: { buffer: this.atlas.tfPrefixSumBuffer } },
        { binding: 17, resource: this.atlas.segSmoothTexture.createView() },
      ],
    });
  }

  /** Refresh GPU bind groups & macrocells immediately after live atlas.setSegVolume(...) swap */
  public refreshAtlasBindings(): void {
    if (this.destroyed) return;
    this.rebuildAtlasBindings();
    this.atlas.updateSegPalette(
      this.atlas.segVolume?.segmentLabels,
      this.params.segVisibility,
      this.params.segOrganOpacity,
    );
    this.syncTransferFunctionAndMacrocells(false);
    this.resetAccumulation();
  }

  public setAtlas(atlas: BrickAtlasGPU, resetView = true): void {
    if (this.destroyed) return;
    this.atlas = atlas;
    this.rebuildAtlasBindings();
    this.atlas.updateSegPalette(
      this.atlas.segVolume?.segmentLabels,
      this.params.segVisibility,
      this.params.segOrganOpacity,
    );
    this.syncTransferFunctionAndMacrocells(true);
    if (resetView) {
      this.resetCamera();
    } else {
      this.resetAccumulation();
    }
  }

  public updateParams(next: Partial<RenderParams> | RenderParams): void {
    if (this.destroyed) return;
    const prev = this.params;
    const merged: RenderParams = {
      ...prev,
      ...next,
      segMaskMode: next.segMaskMode ?? prev.segMaskMode,
      segOrganOpacity: next.segOrganOpacity
        ? { ...next.segOrganOpacity }
        : prev.segOrganOpacity,
      cutawayMode: next.cutawayMode ?? prev.cutawayMode,
      cutPlaneShading: next.cutPlaneShading ?? prev.cutPlaneShading,
      tfThresholdShift: next.tfThresholdShift ?? prev.tfThresholdShift,
      tfOpacityGain: next.tfOpacityGain ?? prev.tfOpacityGain,
      customTfPoints:
        'customTfPoints' in next ? cloneTfPoints(next.customTfPoints) : prev.customTfPoints,
      segVisibility: next.segVisibility ? { ...next.segVisibility } : prev.segVisibility,
      softPosteriorsEnabled: next.softPosteriorsEnabled ?? prev.softPosteriorsEnabled,
      softPosteriorWeights: next.softPosteriorWeights
        ? [
            next.softPosteriorWeights[0],
            next.softPosteriorWeights[1],
            next.softPosteriorWeights[2],
            next.softPosteriorWeights[3],
          ]
        : prev.softPosteriorWeights,
      geometryBoost: next.geometryBoost
        ? cloneGeometryBoost(next.geometryBoost)
        : prev.geometryBoost,
      wand: next.wand ? cloneWandParams(next.wand) : prev.wand,
      clipBox: next.clipBox
        ? {
            min: [next.clipBox.min[0], next.clipBox.min[1], next.clipBox.min[2]],
            max: [next.clipBox.max[0], next.clipBox.max[1], next.clipBox.max[2]],
          }
        : prev.clipBox,
      mprCrosshairUvw: next.mprCrosshairUvw
        ? [next.mprCrosshairUvw[0], next.mprCrosshairUvw[1], next.mprCrosshairUvw[2]]
        : prev.mprCrosshairUvw,
    };

    const tfChanged =
      merged.presetId !== prev.presetId ||
      Math.abs(merged.tfThresholdShift - prev.tfThresholdShift) > 1e-5 ||
      Math.abs(merged.tfOpacityGain - prev.tfOpacityGain) > 1e-5 ||
      !tfPointsEqual(merged.customTfPoints, prev.customTfPoints);

    const segMaskModeChanged = merged.segMaskMode !== prev.segMaskMode;
    const segEnabledChanged = merged.segEnabled !== prev.segEnabled;

    const spectraChanged =
      merged.softPosteriorsEnabled !== prev.softPosteriorsEnabled ||
      !vec4Equal(merged.softPosteriorWeights, prev.softPosteriorWeights) ||
      !geometryBoostEqual(merged.geometryBoost, prev.geometryBoost) ||
      !wandParamsEqual(merged.wand, prev.wand);

    const segPaletteChanged =
      !segVisibilityEqual(merged.segVisibility, prev.segVisibility) ||
      !segOrganOpacityEqual(merged.segOrganOpacity, prev.segOrganOpacity);

    const macrocellChanged =
      tfChanged ||
      segMaskModeChanged ||
      segEnabledChanged ||
      segPaletteChanged ||
      spectraChanged ||
      Math.abs(merged.densityScale - prev.densityScale) > 1e-6 ||
      merged.petEnabled !== prev.petEnabled ||
      Math.abs(merged.petOpacity - prev.petOpacity) > 1e-5;

    const cutSurfaceVisible =
      merged.cutPlaneShading &&
      (merged.cutawayMode !== 'none' || isClipBoxActive(merged.clipBox));

    const cutawayChanged =
      merged.cutawayMode !== prev.cutawayMode ||
      merged.cutPlaneShading !== prev.cutPlaneShading ||
      (merged.cutawayMode !== 'none' &&
        !vec3Equal(merged.mprCrosshairUvw, prev.mprCrosshairUvw)) ||
      (cutSurfaceVisible &&
        (Math.abs(merged.mprWindowCenter - prev.mprWindowCenter) > 1e-4 ||
          Math.abs(merged.mprWindowWidth - prev.mprWindowWidth) > 1e-4));

    const traceDirty =
      macrocellChanged ||
      spectraChanged ||
      segPaletteChanged ||
      cutawayChanged ||
      merged.renderMode !== prev.renderMode ||
      Math.abs(merged.brdfWeight - prev.brdfWeight) > 1e-5 ||
      Math.abs(merged.anisotropyG - prev.anisotropyG) > 1e-5 ||
      Math.abs(merged.lightAzimuthDeg - prev.lightAzimuthDeg) > 1e-4 ||
      Math.abs(merged.lightElevationDeg - prev.lightElevationDeg) > 1e-4 ||
      Math.abs(merged.ambientIntensity - prev.ambientIntensity) > 1e-5 ||
      Math.abs(merged.keyLightIntensity - prev.keyLightIntensity) > 1e-5 ||
      Math.abs(merged.petSuvMin - prev.petSuvMin) > 1e-5 ||
      Math.abs(merged.petSuvMax - prev.petSuvMax) > 1e-5 ||
      Math.abs(merged.segOpacity - prev.segOpacity) > 1e-5 ||
      !vec3Equal(merged.clipBox.min, prev.clipBox.min) ||
      !vec3Equal(merged.clipBox.max, prev.clipBox.max) ||
      (merged.renderMode === 'mip' &&
        (Math.abs(merged.mprWindowCenter - prev.mprWindowCenter) > 1e-4 ||
          Math.abs(merged.mprWindowWidth - prev.mprWindowWidth) > 1e-4));

    const displayDirty =
      traceDirty ||
      Math.abs(merged.exposure - prev.exposure) > 1e-5 ||
      merged.denoiserEnabled !== prev.denoiserEnabled;

    this.params = merged;

    // Lazily trigger 3D Hessian compute only when Tissue Wand or Geometry spectra are actually activated
    const needsHessian =
      merged.wand.enabled ||
      merged.geometryBoost.vesselness > 0.01 ||
      merged.geometryBoost.sheetness > 0.01 ||
      merged.geometryBoost.blobness > 0.01 ||
      merged.geometryBoost.edgeGlass > 0.01;
    if (needsHessian && this.atlas.ensureHessianComputed()) {
      this.rebuildAtlasBindings();
    }

    if (segPaletteChanged) {
      this.atlas.updateSegPalette(
        this.atlas.segVolume?.segmentLabels,
        this.params.segVisibility,
        this.params.segOrganOpacity,
      );
    }

    if (tfChanged) {
      this.syncTransferFunctionAndMacrocells(true);
    } else if (macrocellChanged) {
      this.syncTransferFunctionAndMacrocells(false);
    }

    if (traceDirty) {
      if (
        cutawayChanged ||
        !vec3Equal(merged.clipBox.min, prev.clipBox.min) ||
        !vec3Equal(merged.clipBox.max, prev.clipBox.max)
      ) {
        this.shadowCacheDirty = true;
      }
      this.lastInteractionMs = performance.now();
      this.resetAccumulation();
    } else if (displayDirty) {
      this.needsPresent = true;
    }
  }

  public resetCamera(): void {
    const radius = Math.max(20, this.atlas.ctVolume.geometry.radiusMm);
    this.camera = {
      yaw: 0.34,
      pitch: 0.14,
      distance: radius * 2.85,
      panOffset: [0, 0, 0],
      fovYDeg: 38,
    };
    this.resetAccumulation();
  }

  public setCameraView(preset: CameraViewPreset): void {
    const radius = Math.max(20, this.atlas.ctVolume.geometry.radiusMm);
    this.camera.panOffset = [0, 0, 0];
    this.camera.distance = radius * 2.85;

    switch (preset) {
      case 'anterior':
        this.camera.yaw = 0;
        this.camera.pitch = 0;
        break;
      case 'posterior':
        this.camera.yaw = Math.PI;
        this.camera.pitch = 0;
        break;
      case 'left':
        this.camera.yaw = Math.PI * 0.5;
        this.camera.pitch = 0;
        break;
      case 'right':
        this.camera.yaw = -Math.PI * 0.5;
        this.camera.pitch = 0;
        break;
      case 'superior':
        this.camera.yaw = 0;
        this.camera.pitch = Math.PI * 0.48;
        break;
      case 'inferior':
        this.camera.yaw = 0;
        this.camera.pitch = -Math.PI * 0.48;
        break;
      case 'isometric':
      default:
        this.camera.yaw = 0.58;
        this.camera.pitch = 0.32;
        break;
    }
    this.resetAccumulation();
  }

  public setCameraOrbit(yaw: number, pitch: number, distance?: number): void {
    const radius = Math.max(20, this.atlas.ctVolume.geometry.radiusMm);
    this.camera.panOffset = [0, 0, 0];
    this.camera.yaw = yaw;
    this.camera.pitch = Math.max(-1.52, Math.min(1.52, pitch));
    if (distance !== undefined && Number.isFinite(distance) && distance > 10) {
      this.camera.distance = Math.max(radius * 0.6, Math.min(radius * 12, distance));
    }
    this.resetAccumulation();
  }

  public captureSnapshotPng(): Promise<string> {
    this.needsPresent = true;
    return new Promise((resolve) => {
      this.pendingSnapshotResolve = resolve;
    });
  }

  public getCameraState(): CameraState {
    return {
      ...this.camera,
      panOffset: [...this.camera.panOffset] as Vec3,
    };
  }

  public getSampleCount(): number {
    return this.sampleCount;
  }

  public resetAccumulation(cameraMotionOnly = false): void {
    this.sampleCount = 0;
    this.needsPresent = true;
    this.allowTemporalReproj = cameraMotionOnly && this.hasValidHistory;
    if (!cameraMotionOnly) {
      this.hasValidHistory = false;
    }
  }

  public resize(explicitWidth?: number, explicitHeight?: number): void {
    if (this.destroyed) return;
    this.perfProfile = getPerformanceProfile(this.ctx.maxStorageBufferBindingSize);
    this.dynamicInteractiveScale = Math.max(
      this.perfProfile.minInteractiveScale,
      Math.min(this.perfProfile.maxInteractiveScale, this.dynamicInteractiveScale),
    );
    const dpr = Math.min(window.devicePixelRatio || 1, this.perfProfile.maxDpr);
    const rect = this.canvas.getBoundingClientRect();
    const cssW = explicitWidth ?? (rect.width > 0 ? rect.width : this.canvas.clientWidth || 640);
    const cssH = explicitHeight ?? (rect.height > 0 ? rect.height : this.canvas.clientHeight || 480);

    const maxDim = Math.min(this.perfProfile.maxCanvasDim, this.device.limits.maxTextureDimension2D);
    const nextW = Math.max(64, Math.min(maxDim, Math.round(cssW * dpr)));
    const nextH = Math.max(64, Math.min(maxDim, Math.round(cssH * dpr)));

    if (nextW === this.width && nextH === this.height && this.accumTexA !== null) {
      return;
    }

    this.width = nextW;
    this.height = nextH;
    this.activeWidth = nextW;
    this.activeHeight = nextH;
    this.canvas.width = nextW;
    this.canvas.height = nextH;

    this.reallocateRenderTargets();
    this.resetAccumulation();
  }

  private destroyRenderTargets(): void {
    this.accumTexA?.destroy();
    this.accumTexB?.destroy();
    this.gbufTexA?.destroy();
    this.gbufTexB?.destroy();
    this.albedoTex?.destroy();
    this.denoiseTexA?.destroy();
    this.denoiseTexB?.destroy();
    this.accumTexA = null;
    this.accumTexB = null;
    this.gbufTexA = null;
    this.gbufTexB = null;
    this.albedoTex = null;
    this.denoiseTexA = null;
    this.denoiseTexB = null;
  }

  private reallocateRenderTargets(): void {
    this.destroyRenderTargets();

    const size: [number, number, number] = [this.width, this.height, 1];
    const rwUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;

    this.accumTexA = this.device.createTexture({
      label: 'PathTrace Accum A (rgba32float)',
      size,
      format: 'rgba32float',
      usage: rwUsage,
    });
    this.accumTexB = this.device.createTexture({
      label: 'PathTrace Accum B (rgba32float)',
      size,
      format: 'rgba32float',
      usage: rwUsage,
    });
    this.gbufTexA = this.device.createTexture({
      label: 'PathTrace G-Buffer A (rgba16float)',
      size,
      format: 'rgba16float',
      usage: rwUsage,
    });
    this.gbufTexB = this.device.createTexture({
      label: 'PathTrace G-Buffer B (rgba16float)',
      size,
      format: 'rgba16float',
      usage: rwUsage,
    });
    this.albedoTex = this.device.createTexture({
      label: 'PathTrace Albedo G-Buffer (rgba16float)',
      size,
      format: 'rgba16float',
      usage: rwUsage,
    });
    this.denoiseTexA = this.device.createTexture({
      label: 'SVGF Denoise A (rgba16float)',
      size,
      format: 'rgba16float',
      usage: rwUsage,
    });
    this.denoiseTexB = this.device.createTexture({
      label: 'SVGF Denoise B (rgba16float)',
      size,
      format: 'rgba16float',
      usage: rwUsage,
    });

    const accumAView = this.accumTexA.createView();
    const accumBView = this.accumTexB.createView();
    const gbufAView = this.gbufTexA.createView();
    const gbufBView = this.gbufTexB.createView();
    const albedoView = this.albedoTex.createView();
    const blueNoiseView = this.blueNoiseTex.createView();
    const denoiseAView = this.denoiseTexA.createView();
    const denoiseBView = this.denoiseTexB.createView();

    this.ptFrameBindGroupWriteA = this.device.createBindGroup({
      label: 'PathTrace Frame BG (Write A)',
      layout: this.ptFrameBgl,
      entries: [
        { binding: 0, resource: { buffer: this.ptUniformBuffer } },
        { binding: 1, resource: accumBView },
        { binding: 2, resource: accumAView },
        { binding: 3, resource: gbufAView },
        { binding: 4, resource: gbufBView },
        { binding: 5, resource: albedoView },
        { binding: 6, resource: blueNoiseView },
      ],
    });
    this.ptFrameBindGroupWriteB = this.device.createBindGroup({
      label: 'PathTrace Frame BG (Write B)',
      layout: this.ptFrameBgl,
      entries: [
        { binding: 0, resource: { buffer: this.ptUniformBuffer } },
        { binding: 1, resource: accumAView },
        { binding: 2, resource: accumBView },
        { binding: 3, resource: gbufBView },
        { binding: 4, resource: gbufAView },
        { binding: 5, resource: albedoView },
        { binding: 6, resource: blueNoiseView },
      ],
    });

    this.svgfPass0FromA = this.device.createBindGroup({
      label: 'SVGF Pass 0 (Accum A -> Denoise A)',
      layout: this.svgfBgl,
      entries: [
        { binding: 0, resource: { buffer: this.svgfUniformBuffers[0] } },
        { binding: 1, resource: accumAView },
        { binding: 2, resource: gbufAView },
        { binding: 3, resource: denoiseAView },
        { binding: 4, resource: albedoView },
      ],
    });
    this.svgfPass0FromB = this.device.createBindGroup({
      label: 'SVGF Pass 0 (Accum B -> Denoise A)',
      layout: this.svgfBgl,
      entries: [
        { binding: 0, resource: { buffer: this.svgfUniformBuffers[0] } },
        { binding: 1, resource: accumBView },
        { binding: 2, resource: gbufBView },
        { binding: 3, resource: denoiseAView },
        { binding: 4, resource: albedoView },
      ],
    });
    this.svgfPass1AtoB_GbufA = this.device.createBindGroup({
      label: 'SVGF Pass 1 (Denoise A -> B, Gbuf A)',
      layout: this.svgfBgl,
      entries: [
        { binding: 0, resource: { buffer: this.svgfUniformBuffers[1] } },
        { binding: 1, resource: denoiseAView },
        { binding: 2, resource: gbufAView },
        { binding: 3, resource: denoiseBView },
        { binding: 4, resource: albedoView },
      ],
    });
    this.svgfPass1AtoB_GbufB = this.device.createBindGroup({
      label: 'SVGF Pass 1 (Denoise A -> B, Gbuf B)',
      layout: this.svgfBgl,
      entries: [
        { binding: 0, resource: { buffer: this.svgfUniformBuffers[1] } },
        { binding: 1, resource: denoiseAView },
        { binding: 2, resource: gbufBView },
        { binding: 3, resource: denoiseBView },
        { binding: 4, resource: albedoView },
      ],
    });
    this.svgfPass2BtoA_GbufA = this.device.createBindGroup({
      label: 'SVGF Pass 2 (Denoise B -> A, Gbuf A)',
      layout: this.svgfBgl,
      entries: [
        { binding: 0, resource: { buffer: this.svgfUniformBuffers[2] } },
        { binding: 1, resource: denoiseBView },
        { binding: 2, resource: gbufAView },
        { binding: 3, resource: denoiseAView },
        { binding: 4, resource: albedoView },
      ],
    });
    this.svgfPass2BtoA_GbufB = this.device.createBindGroup({
      label: 'SVGF Pass 2 (Denoise B -> A, Gbuf B)',
      layout: this.svgfBgl,
      entries: [
        { binding: 0, resource: { buffer: this.svgfUniformBuffers[2] } },
        { binding: 1, resource: denoiseBView },
        { binding: 2, resource: gbufBView },
        { binding: 3, resource: denoiseAView },
        { binding: 4, resource: albedoView },
      ],
    });

    this.tonemapBgDenoiseA = this.device.createBindGroup({
      label: 'Tonemap BG (Denoise A)',
      layout: this.tonemapBgl,
      entries: [
        { binding: 0, resource: { buffer: this.tonemapUniformBuffer } },
        { binding: 1, resource: denoiseAView },
      ],
    });
    this.tonemapBgDenoiseB = this.device.createBindGroup({
      label: 'Tonemap BG (Denoise B - 2-pass Fast SVGF)',
      layout: this.tonemapBgl,
      entries: [
        { binding: 0, resource: { buffer: this.tonemapUniformBuffer } },
        { binding: 1, resource: denoiseBView },
      ],
    });
    this.tonemapBgAccumA = this.device.createBindGroup({
      label: 'Tonemap BG (Accum A)',
      layout: this.tonemapBgl,
      entries: [
        { binding: 0, resource: { buffer: this.tonemapUniformBuffer } },
        { binding: 1, resource: accumAView },
      ],
    });
    this.tonemapBgAccumB = this.device.createBindGroup({
      label: 'Tonemap BG (Accum B)',
      layout: this.tonemapBgl,
      entries: [
        { binding: 0, resource: { buffer: this.tonemapUniformBuffer } },
        { binding: 1, resource: accumBView },
      ],
    });
  }

  private computeCameraBasis(): { eye: Vec3; right: Vec3; up: Vec3; forward: Vec3 } {
    const target = vec3Add(this.atlas.ctVolume.geometry.centerMm, this.camera.panOffset);
    const cosPitch = Math.cos(this.camera.pitch);
    const sinPitch = Math.sin(this.camera.pitch);
    const sinYaw = Math.sin(this.camera.yaw);
    const cosYaw = Math.cos(this.camera.yaw);

    // LPS patient space: +Z Superior (head up), -Y Anterior (front), +X Patient Left (screen right)
    const offset: Vec3 = [
      sinYaw * cosPitch * this.camera.distance,
      -cosYaw * cosPitch * this.camera.distance,
      sinPitch * this.camera.distance,
    ];
    const eye = vec3Add(target, offset);
    const forward = vec3Normalize(vec3Sub(target, eye));
    const worldUp: Vec3 = [0, 0, 1];
    const right = vec3Normalize(vec3Cross(forward, worldUp));
    const up = vec3Normalize(vec3Cross(right, forward));

    return { eye, right, up, forward };
  }

  private buildCameraViewProj(
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    tanHalfFov: number,
    aspect: number,
  ): Float32Array {
    const invRx = 1 / Math.max(1e-6, aspect * tanHalfFov);
    const invUy = 1 / Math.max(1e-6, tanHalfFov);
    const rx: Vec3 = [right[0] * invRx, right[1] * invRx, right[2] * invRx];
    const uy: Vec3 = [up[0] * invUy, up[1] * invUy, up[2] * invUy];
    const tx = -vec3Dot(eye, rx);
    const ty = -vec3Dot(eye, uy);
    const tf = -vec3Dot(eye, forward);

    // Column-major 4x4 matching raygen exactly: clip.xy / clip.w == (ndcX, ndcY)
    return new Float32Array([
      rx[0], uy[0], forward[0], forward[0],
      rx[1], uy[1], forward[1], forward[1],
      rx[2], uy[2], forward[2], forward[2],
      tx, ty, tf, tf,
    ]);
  }

  private writePathTraceUniforms(
    nextSample: number,
    activeW: number,
    activeH: number,
    isInteracting: boolean,
    nowMs: number,
  ): void {
    const geom = this.atlas.ctVolume.geometry;
    const { eye, right, up, forward } = this.computeCameraBasis();

    const tanHalfFov = Math.tan(((this.camera.fovYDeg * Math.PI) / 180) * 0.5);
    const aspect = this.width / Math.max(1, this.height);
    const effSpacing = this.atlas.effectiveSpacingMm;
    const minSpacing = Math.min(effSpacing[0], effSpacing[1], effSpacing[2]);

    // Directional key light anchored relative to camera frame for consistent clinical shading
    const azRad = (this.params.lightAzimuthDeg * Math.PI) / 180;
    const elRad = (this.params.lightElevationDeg * Math.PI) / 180;
    const lx = Math.cos(elRad) * Math.sin(azRad);
    const ly = Math.sin(elRad);
    const lz = -Math.cos(elRad) * Math.cos(azRad);
    const lightWorld = vec3Normalize([
      right[0] * lx + up[0] * ly + forward[0] * lz,
      right[1] * lx + up[1] * ly + forward[1] * lz,
      right[2] * lx + up[2] * ly + forward[2] * lz,
    ]);
    const rimWorld = vec3Normalize([
      -lightWorld[0] * 0.85,
      lightWorld[1] * 0.35 + 0.45,
      -lightWorld[2] * 0.85,
    ]);

    // Dynamically determine camera-facing octant & dominant half-cut axis in patient volume basis
    const eyeFromCenter = vec3Normalize(vec3Sub(eye, geom.centerMm));
    const dotX = vec3Dot(eyeFromCenter, geom.direction[0]);
    const dotY = vec3Dot(eyeFromCenter, geom.direction[1]);
    const dotZ = vec3Dot(eyeFromCenter, geom.direction[2]);
    const octantMask = (dotX >= 0 ? 1 : 0) | (dotY >= 0 ? 2 : 0) | (dotZ >= 0 ? 4 : 0);
    const absX = Math.abs(dotX);
    const absY = Math.abs(dotY);
    const absZ = Math.abs(dotZ);
    const halfAxis = absX >= absY && absX >= absZ ? 0 : absY >= absZ ? 1 : 2;
    const cutawayModeU32 =
      this.params.cutawayMode === 'half'
        ? 1
        : this.params.cutawayMode === 'quad'
          ? 2
          : this.params.cutawayMode === 'slab'
            ? 3
            : 0;

    // Rebuild 3D Volumetric Shadow + AO Cache when dirty or light rotates past profile threshold.
    // During active finger/mouse drag, throttle rebuilds by cooldown so touch-orbit never stutters.
    const lightDot = vec3Dot(lightWorld, this.lastShadowKeyDir);
    const cutOrientationChanged =
      cutawayModeU32 !== 0 &&
      (octantMask !== this.lastShadowOctantMask || halfAxis !== this.lastShadowHalfAxis);
    const cooldownElapsed =
      !isInteracting || nowMs - this.lastShadowBuildMs >= this.perfProfile.shadowDragCooldownMs;
    const lightMovedEnough = lightDot < this.perfProfile.shadowAngleCosThreshold;
    if (this.shadowCacheDirty || (cooldownElapsed && (lightMovedEnough || cutOrientationChanged))) {
      this.atlas.rebuildShadowCache({
        keyDirWorld: lightWorld,
        rimDirWorld: rimWorld,
        densityScale: this.params.densityScale,
        clipMin: this.params.clipBox.min,
        clipMax: this.params.clipBox.max,
        cutawayOrigin: this.params.mprCrosshairUvw,
        slabHalfWidthUvw: SLAB_HALF_WIDTH_UVW,
        cutawayModeU32,
        octantMask,
        halfAxis,
        maskOpts: this.buildMacrocellMaskOptions(),
      });
      this.lastShadowKeyDir = [lightWorld[0], lightWorld[1], lightWorld[2]];
      this.lastShadowOctantMask = octantMask;
      this.lastShadowHalfAxis = halfAxis;
      this.lastShadowBuildMs = nowMs;
      this.shadowCacheDirty = false;
    }

    const f32 = this.ptUniformF32;
    const u32 = this.ptUniformU32;

    // 0..63: 4 matrices
    f32.set(geom.worldToUvw, 0);
    f32.set(geom.uvwToWorld, 16);
    f32.set(this.ctUvwToPetUvw, 32);
    f32.set(this.ctUvwToSegUvw, 48);

    // 64..79: Camera
    f32[64] = eye[0];
    f32[65] = eye[1];
    f32[66] = eye[2];
    f32[67] = tanHalfFov;

    f32[68] = right[0];
    f32[69] = right[1];
    f32[70] = right[2];
    f32[71] = aspect;

    f32[72] = up[0];
    f32[73] = up[1];
    f32[74] = up[2];
    f32[75] = geom.radiusMm;

    f32[76] = forward[0];
    f32[77] = forward[1];
    f32[78] = forward[2];
    f32[79] = this.atlas.huShift;

    // 80..107: Volume geometry & direction
    f32[80] = this.atlas.volumeDims[0];
    f32[81] = this.atlas.volumeDims[1];
    f32[82] = this.atlas.volumeDims[2];
    f32[83] = minSpacing;

    f32[84] = effSpacing[0];
    f32[85] = effSpacing[1];
    f32[86] = effSpacing[2];
    f32[87] = 0;

    f32[88] = this.atlas.stats.atlasDims[0];
    f32[89] = this.atlas.stats.atlasDims[1];
    f32[90] = this.atlas.stats.atlasDims[2];
    f32[91] = 0;

    u32[92] = this.atlas.gridDims[0];
    u32[93] = this.atlas.gridDims[1];
    u32[94] = this.atlas.gridDims[2];
    u32[95] = this.atlas.stats.totalBricks;

    f32[96] = geom.direction[0][0];
    f32[97] = geom.direction[0][1];
    f32[98] = geom.direction[0][2];
    f32[99] = this.atlas.domainMin;

    f32[100] = geom.direction[1][0];
    f32[101] = geom.direction[1][1];
    f32[102] = geom.direction[1][2];
    f32[103] = this.atlas.domainMax;

    f32[104] = geom.direction[2][0];
    f32[105] = geom.direction[2][1];
    f32[106] = geom.direction[2][2];
    f32[107] = this.params.densityScale;

    // 108..123: Clip box (tightened to visible SEG bounds in Isolate mode) & lighting
    let clipMinX = this.params.clipBox.min[0];
    let clipMinY = this.params.clipBox.min[1];
    let clipMinZ = this.params.clipBox.min[2];
    let clipMaxX = this.params.clipBox.max[0];
    let clipMaxY = this.params.clipBox.max[1];
    let clipMaxZ = this.params.clipBox.max[2];

    const petActive = Boolean(this.params.petEnabled && this.atlas.petVolume !== null);
    const segActive = Boolean(this.params.segEnabled && this.atlas.segVolume !== null);
    const softActive = Boolean(this.params.softPosteriorsEnabled && this.atlas.hasSoftPosteriors);
    if (
      segActive &&
      this.params.segMaskMode === 'isolate' &&
      !petActive &&
      !softActive &&
      this.atlas.activeSegBoundsUvw
    ) {
      const b = this.atlas.activeSegBoundsUvw;
      clipMinX = Math.max(clipMinX, b.min[0]);
      clipMinY = Math.max(clipMinY, b.min[1]);
      clipMinZ = Math.max(clipMinZ, b.min[2]);
      clipMaxX = Math.min(clipMaxX, b.max[0]);
      clipMaxY = Math.min(clipMaxY, b.max[1]);
      clipMaxZ = Math.min(clipMaxZ, b.max[2]);
    }

    f32[108] = clipMinX;
    f32[109] = clipMinY;
    f32[110] = clipMinZ;
    f32[111] = this.params.brdfWeight;

    f32[112] = clipMaxX;
    f32[113] = clipMaxY;
    f32[114] = clipMaxZ;
    f32[115] = this.params.anisotropyG;

    f32[116] = lightWorld[0];
    f32[117] = lightWorld[1];
    f32[118] = lightWorld[2];
    f32[119] = this.params.keyLightIntensity;

    f32[120] = this.params.ambientIntensity;
    f32[121] = this.params.exposure;
    f32[122] = this.params.mprWindowCenter;
    f32[123] = this.params.mprWindowWidth;

    // 124..131: PET & SEG
    f32[124] = this.params.petOpacity;
    f32[125] = this.params.petSuvMin;
    f32[126] = this.params.petSuvMax;
    f32[127] = this.params.segOpacity;

    const segDims = this.atlas.segVolume?.geometry.dimensions ?? [1, 1, 1];
    const segMaskModeF32 =
      this.params.segMaskMode === 'isolate'
        ? 1.0
        : this.params.segMaskMode === 'glass'
          ? 2.0
          : 0.0;
    f32[128] = segDims[0];
    f32[129] = segDims[1];
    f32[130] = segDims[2];
    f32[131] = segMaskModeF32;

    // 132..139: Screen (active dynamic resolution) & mode flags
    u32[132] = activeW;
    u32[133] = activeH;
    u32[134] = nextSample;
    u32[135] = this.frameIndex;

    const renderModeU32 =
      this.params.renderMode === 'pathtrace' ? 0 : this.params.renderMode === 'dvr' ? 1 : 2;
    u32[136] = renderModeU32;
    u32[137] = this.params.petEnabled && this.atlas.petVolume ? 1 : 0;
    u32[138] = this.params.segEnabled && this.atlas.segVolume ? 1 : 0;
    u32[139] = TF_RESOLUTION;

    // 140..147: Surgical cutaway origin & flags
    f32[140] = this.params.mprCrosshairUvw[0];
    f32[141] = this.params.mprCrosshairUvw[1];
    f32[142] = this.params.mprCrosshairUvw[2];
    f32[143] = SLAB_HALF_WIDTH_UVW;

    u32[144] = cutawayModeU32;
    u32[145] = this.params.cutPlaneShading ? 1 : 0;
    u32[146] = octantMask;
    u32[147] = halfAxis;

    // 148..179: Intentional Learned Tissue Spectra Engine (Layers 1, 2, 3)
    const sw = this.params.softPosteriorWeights;
    f32[148] = sw[0];
    f32[149] = sw[1];
    f32[150] = sw[2];
    f32[151] = sw[3];

    const gb = this.params.geometryBoost;
    f32[152] = gb.vesselness;
    f32[153] = gb.sheetness;
    f32[154] = gb.blobness;
    f32[155] = gb.edgeGlass;

    const wand = this.params.wand;
    f32[156] = wand.enabled && wand.hasPositive ? 1.0 : 0.0;
    f32[157] = wand.hasNegative ? 1.0 : 0.0;
    f32[158] = wand.specificity;
    f32[159] = wand.glassContext ? 1.0 : 0.0;

    f32[160] = wand.positiveFeatA[0];
    f32[161] = wand.positiveFeatA[1];
    f32[162] = wand.positiveFeatA[2];
    f32[163] = wand.positiveFeatA[3];

    f32[164] = wand.positiveFeatB[0];
    f32[165] = wand.positiveFeatB[1];
    f32[166] = wand.positiveFeatB[2];
    f32[167] = wand.positiveFeatB[3];

    f32[168] = wand.negativeFeatA[0];
    f32[169] = wand.negativeFeatA[1];
    f32[170] = wand.negativeFeatA[2];
    f32[171] = wand.negativeFeatA[3];

    f32[172] = wand.negativeFeatB[0];
    f32[173] = wand.negativeFeatB[1];
    f32[174] = wand.negativeFeatB[2];
    f32[175] = wand.negativeFeatB[3];

    const maxBounces = isInteracting
      ? this.perfProfile.interactiveMaxBounces
      : this.perfProfile.settledMaxBounces;
    const fastInteractive = isInteracting && this.perfProfile.isMobile ? 1 : 0;

    u32[176] = this.params.softPosteriorsEnabled && this.atlas.hasSoftPosteriors ? 1 : 0;
    u32[177] = this.atlas.ctVolume.modality === 'CT' ? 1 : 0;
    u32[178] = maxBounces;
    u32[179] = fastInteractive;

    // 180..203: Volumetric Temporal Reprojection & 8^3 Sub-Macrocell Grid
    f32.set(this.prevViewProj, 180);
    const reprojOk =
      nextSample === 1 &&
      this.allowTemporalReproj &&
      this.hasValidHistory &&
      this.prevActiveWidth === activeW &&
      this.prevActiveHeight === activeH;
    f32[196] = reprojOk ? 1.0 : 0.0;
    f32[197] = this.prevActiveWidth;
    f32[198] = this.prevActiveHeight;
    f32[199] = 0.0;

    u32[200] = this.atlas.subGridDims[0];
    u32[201] = this.atlas.subGridDims[1];
    u32[202] = this.atlas.subGridDims[2];
    u32[203] = this.atlas.totalSubCells;

    this.device.queue.writeBuffer(this.ptUniformBuffer, 0, this.ptUniformArrayBuffer);

    // Snapshot current camera projection for next frame's temporal reprojection
    this.prevViewProj = this.buildCameraViewProj(eye, right, up, forward, tanHalfFov, aspect);
    this.prevActiveWidth = activeW;
    this.prevActiveHeight = activeH;
    this.hasValidHistory = true;
    this.allowTemporalReproj = false;
  }

  private writeSvgfUniform(
    buf: GPUBuffer,
    stepSize: number,
    sampleCount: number,
    activeW: number,
    activeH: number,
  ): void {
    const ab = new ArrayBuffer(SVGF_UNIFORM_BYTES);
    const u32 = new Uint32Array(ab);
    const f32 = new Float32Array(ab);

    u32[0] = activeW;
    u32[1] = activeH;
    u32[2] = stepSize;
    u32[3] = sampleCount;

    u32[4] = this.params.denoiserEnabled ? 1 : 0;
    u32[5] = this.encodeSrgb ? 1 : 0;
    u32[6] = this.width;
    u32[7] = this.height;

    f32[8] = this.params.exposure;
    f32[9] = 0.58; // phiColor
    f32[10] = 28.0; // phiNormal power
    f32[11] = 0.025; // phiDepth

    this.device.queue.writeBuffer(buf, 0, ab);
  }

  public renderFrame(): FrameTelemetry {
    const now = performance.now();
    const dtMs = Math.max(0.1, now - this.lastFrameTime);
    this.lastFrameTime = now;
    this.smoothedFrameMs = this.smoothedFrameMs * 0.88 + dtMs * 0.12;
    this.smoothedFps = 1000 / Math.max(0.5, this.smoothedFrameMs);

    if (
      this.destroyed ||
      !this.ptFrameBindGroupWriteA ||
      !this.ptFrameBindGroupWriteB ||
      !this.svgfPass0FromA ||
      !this.svgfPass0FromB ||
      !this.svgfPass1AtoB_GbufA ||
      !this.svgfPass1AtoB_GbufB ||
      !this.svgfPass2BtoA_GbufA ||
      !this.svgfPass2BtoA_GbufB ||
      !this.tonemapBgDenoiseA ||
      !this.tonemapBgDenoiseB ||
      !this.tonemapBgAccumA ||
      !this.tonemapBgAccumB
    ) {
      return this.buildTelemetry();
    }

    // Closed-Loop Dynamic Interactive Resolution Scaler (DRS):
    // Smoothly adapts drag resolution to maintain ~50-60 fps across phones and laptops,
    // then snaps cleanly to full resolution once settled and stops at profile.maxConvergedSamples.
    const isInteracting =
      this.dragMode !== null || now - this.lastInteractionMs < INTERACTIVE_SETTLE_MS;
    if (isInteracting && now - this.lastDrsUpdateMs >= 160) {
      this.lastDrsUpdateMs = now;
      if (this.smoothedFrameMs > 24) {
        this.dynamicInteractiveScale = Math.max(
          this.perfProfile.minInteractiveScale,
          this.dynamicInteractiveScale - 0.04,
        );
      } else if (this.smoothedFrameMs < 13) {
        this.dynamicInteractiveScale = Math.min(
          this.perfProfile.maxInteractiveScale,
          this.dynamicInteractiveScale + 0.03,
        );
      }
    }

    const targetScale = isInteracting ? this.dynamicInteractiveScale : 1.0;
    const nextActiveW = Math.max(64, Math.min(this.width, Math.round(this.width * targetScale)));
    const nextActiveH = Math.max(64, Math.min(this.height, Math.round(this.height * targetScale)));

    if (nextActiveW !== this.activeWidth || nextActiveH !== this.activeHeight) {
      this.activeWidth = nextActiveW;
      this.activeHeight = nextActiveH;
      this.sampleCount = 0;
      this.allowTemporalReproj = false;
      this.hasValidHistory = false;
      this.needsPresent = true;
    }

    const shouldTrace = this.sampleCount < this.perfProfile.maxConvergedSamples;
    if (!shouldTrace && !this.needsPresent) {
      return this.buildTelemetry();
    }

    const wgX = Math.ceil(this.activeWidth / 8);
    const wgY = Math.ceil(this.activeHeight / 8);

    if (shouldTrace) {
      this.sampleCount += 1;
      this.frameIndex = (this.frameIndex + 1) >>> 0;
      // Always flip ping-pong target every traced frame so accumIn & prevGbufIn hold the previous frame!
      this.latestAccumIsA = !this.latestAccumIsA;
      this.writePathTraceUniforms(
        this.sampleCount,
        this.activeWidth,
        this.activeHeight,
        isInteracting,
        now,
      );
    }

    const useDenoiser =
      this.params.denoiserEnabled &&
      this.params.renderMode === 'pathtrace' &&
      this.sampleCount < SVGF_SAMPLE_CUTOFF;
    // 2-pass Fast SVGF (step 1 -> step 4) on phones or during active drag saves 33% SVGF bandwidth
    const useFastSvgf = useDenoiser && (this.perfProfile.useFastSvgfAlways || isInteracting);

    if (useDenoiser) {
      if (useFastSvgf) {
        this.writeSvgfUniform(
          this.svgfUniformBuffers[0],
          1,
          this.sampleCount,
          this.activeWidth,
          this.activeHeight,
        );
        this.writeSvgfUniform(
          this.svgfUniformBuffers[1],
          4,
          this.sampleCount,
          this.activeWidth,
          this.activeHeight,
        );
      } else {
        for (let i = 0; i < ATROUS_STEPS.length; i++) {
          this.writeSvgfUniform(
            this.svgfUniformBuffers[i],
            ATROUS_STEPS[i],
            this.sampleCount,
            this.activeWidth,
            this.activeHeight,
          );
        }
      }
    }
    this.writeSvgfUniform(
      this.tonemapUniformBuffer,
      1,
      this.sampleCount,
      this.activeWidth,
      this.activeHeight,
    );

    const encoder = this.device.createCommandEncoder({ label: 'Kinesis Volumetric Frame' });

    // 1. Progressive Path Trace / DVR / MIP Compute Pass (override-specialized pipeline)
    if (shouldTrace) {
      const ptPass = encoder.beginComputePass({ label: 'Volumetric Trace Pass' });
      ptPass.setPipeline(this.getActivePtPipeline());
      ptPass.setBindGroup(0, this.ptAtlasBindGroup);
      ptPass.setBindGroup(
        1,
        this.latestAccumIsA ? this.ptFrameBindGroupWriteA : this.ptFrameBindGroupWriteB,
      );
      ptPass.dispatchWorkgroups(wgX, wgY, 1);
      ptPass.end();
    }

    // 2. Edge-Stopping Albedo-Demodulated À-Trous SVGF Denoiser (2-pass mobile/drag, 3-pass desktop settled)
    if (useDenoiser) {
      const pass0 = encoder.beginComputePass({ label: 'SVGF Atrous Step 1' });
      pass0.setPipeline(this.svgfPipeline);
      pass0.setBindGroup(0, this.latestAccumIsA ? this.svgfPass0FromA : this.svgfPass0FromB);
      pass0.dispatchWorkgroups(wgX, wgY, 1);
      pass0.end();

      const pass1 = encoder.beginComputePass({
        label: useFastSvgf ? 'SVGF Atrous Step 4 (Fast Final)' : 'SVGF Atrous Step 2',
      });
      pass1.setPipeline(this.svgfPipeline);
      pass1.setBindGroup(
        0,
        this.latestAccumIsA ? this.svgfPass1AtoB_GbufA : this.svgfPass1AtoB_GbufB,
      );
      pass1.dispatchWorkgroups(wgX, wgY, 1);
      pass1.end();

      if (!useFastSvgf) {
        const pass2 = encoder.beginComputePass({ label: 'SVGF Atrous Step 4' });
        pass2.setPipeline(this.svgfPipeline);
        pass2.setBindGroup(
          0,
          this.latestAccumIsA ? this.svgfPass2BtoA_GbufA : this.svgfPass2BtoA_GbufB,
        );
        pass2.dispatchWorkgroups(wgX, wgY, 1);
        pass2.end();
      }
    }

    // 3. ACES Filmic Tonemap & Swapchain Present
    const swapView = this.canvasContext.getCurrentTexture().createView();
    const renderPass = encoder.beginRenderPass({
      label: 'ACES Filmic Tonemap Pass',
      colorAttachments: [
        {
          view: swapView,
          clearValue: { r: 0.008, g: 0.01, b: 0.015, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    renderPass.setPipeline(this.tonemapPipeline);
    const tonemapBg = useDenoiser
      ? useFastSvgf
        ? this.tonemapBgDenoiseB
        : this.tonemapBgDenoiseA
      : this.latestAccumIsA
        ? this.tonemapBgAccumA
        : this.tonemapBgAccumB;
    renderPass.setBindGroup(0, tonemapBg);
    renderPass.draw(3, 1, 0, 0);
    renderPass.end();

    this.device.queue.submit([encoder.finish()]);
    this.needsPresent = false;

    if (this.pendingSnapshotResolve) {
      const resolve = this.pendingSnapshotResolve;
      this.pendingSnapshotResolve = null;
      try {
        resolve(this.canvas.toDataURL('image/png'));
      } catch {
        resolve('');
      }
    }

    return this.buildTelemetry();
  }

  private buildTelemetry(): FrameTelemetry {
    return {
      fps: Math.round(this.smoothedFps),
      frameTimeMs: Number(this.smoothedFrameMs.toFixed(1)),
      sampleCount: this.sampleCount,
      renderWidth: this.activeWidth,
      renderHeight: this.activeHeight,
      activeBricks: this.atlas.stats.allocatedBricks,
      totalBricks: this.atlas.stats.totalBricks,
      vramMB: Number((this.atlas.stats.vramBytes / (1024 * 1024)).toFixed(1)),
      gpuBackend: this.ctx.adapterLabel,
      cursorWorldMm: null,
      cursorHu: null,
      cursorSuv: null,
      cursorSegLabel: null,
    };
  }

  public start(onTelemetry?: (telemetry: FrameTelemetry) => void): void {
    if (this.destroyed || this.rafId !== null) return;
    const tick = () => {
      if (this.destroyed) return;
      const telemetry = this.renderFrame();
      onTelemetry?.(telemetry);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  public stop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  // -------------------------------------------------------------------------
  // Smooth Pointer Orbit / Pan / Multi-Touch Pinch-Zoom / Double-Tap Reset & ResizeObserver
  // -------------------------------------------------------------------------
  private seedPinchFromPointers(): void {
    const pts = Array.from(this.activePointers.values());
    if (pts.length < 2) return;
    const p1 = pts[0];
    const p2 = pts[1];
    this.lastPinchDist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    this.lastPinchMidX = (p1.x + p2.x) * 0.5;
    this.lastPinchMidY = (p1.y + p2.y) * 0.5;
  }

  private readonly onPointerDown = (e: PointerEvent): void => {
    if (this.destroyed) return;
    if (e.pointerType === 'mouse' && e.button !== 0 && e.button !== 1 && e.button !== 2) return;

    this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events without active capture
    }

    if (this.activePointers.size === 1) {
      this.activePointerId = e.pointerId;
      this.dragMode = e.button === 1 || e.button === 2 || e.shiftKey ? 'pan' : 'orbit';
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.tapStartX = e.clientX;
      this.tapStartY = e.clientY;
      this.tapStartMs = performance.now();
      this.tapMoved = false;
    } else if (this.activePointers.size === 2) {
      this.dragMode = 'pinch';
      this.tapMoved = true;
      this.seedPinchFromPointers();
    }
  };

  private readonly onPointerMove = (e: PointerEvent): void => {
    if (this.destroyed || !this.activePointers.has(e.pointerId)) return;
    this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (this.activePointers.size >= 2) {
      const pts = Array.from(this.activePointers.values());
      const p1 = pts[0];
      const p2 = pts[1];
      const curDist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      const curMidX = (p1.x + p2.x) * 0.5;
      const curMidY = (p1.y + p2.y) * 0.5;

      let changed = false;
      if (this.lastPinchDist > 1 && curDist > 1) {
        const ratio = this.lastPinchDist / curDist;
        if (Math.abs(ratio - 1) > 1e-4) {
          const radius = Math.max(20, this.atlas.ctVolume.geometry.radiusMm);
          this.camera.distance = Math.max(
            radius * 0.45,
            Math.min(radius * 12.0, this.camera.distance * ratio),
          );
          changed = true;
        }
      }

      const dx = curMidX - this.lastPinchMidX;
      const dy = curMidY - this.lastPinchMidY;
      if (Math.abs(dx) >= 0.01 || Math.abs(dy) >= 0.01) {
        const { right, up } = this.computeCameraBasis();
        const panScale =
          (this.camera.distance * 0.0014) / Math.max(0.25, this.canvas.clientHeight / 600);
        const delta = vec3Add(vec3Scale(right, -dx * panScale), vec3Scale(up, dy * panScale));
        this.camera.panOffset = vec3Add(this.camera.panOffset, delta);
        changed = true;
      }

      this.lastPinchDist = curDist;
      this.lastPinchMidX = curMidX;
      this.lastPinchMidY = curMidY;

      if (changed) {
        this.lastInteractionMs = performance.now();
        this.resetAccumulation(true);
      }
      return;
    }

    if (this.activePointerId !== e.pointerId || !this.dragMode || this.dragMode === 'pinch') return;

    if (!this.tapMoved && Math.hypot(e.clientX - this.tapStartX, e.clientY - this.tapStartY) > 10) {
      this.tapMoved = true;
    }

    const dx = e.clientX - this.lastPointerX;
    const dy = e.clientY - this.lastPointerY;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;

    if (Math.abs(dx) < 0.01 && Math.abs(dy) < 0.01) return;

    if (this.dragMode === 'orbit') {
      const sensitivity = 0.0065;
      this.camera.yaw -= dx * sensitivity;
      const maxPitch = Math.PI * 0.492;
      this.camera.pitch = Math.max(
        -maxPitch,
        Math.min(maxPitch, this.camera.pitch + dy * sensitivity),
      );
    } else {
      const { right, up } = this.computeCameraBasis();
      const panScale = (this.camera.distance * 0.0014) / Math.max(0.25, this.canvas.clientHeight / 600);
      const delta = vec3Add(vec3Scale(right, -dx * panScale), vec3Scale(up, dy * panScale));
      this.camera.panOffset = vec3Add(this.camera.panOffset, delta);
    }

    this.lastInteractionMs = performance.now();
    this.resetAccumulation(true);
  };

  private readonly onPointerUp = (e: PointerEvent): void => {
    if (!this.activePointers.has(e.pointerId)) return;
    try {
      this.canvas.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }

    const now = performance.now();
    if (
      e.type === 'pointerup' &&
      e.pointerType !== 'mouse' &&
      this.activePointers.size === 1 &&
      !this.tapMoved &&
      now - this.tapStartMs < 300
    ) {
      if (
        now - this.lastTapMs < 300 &&
        Math.hypot(e.clientX - this.lastTapX, e.clientY - this.lastTapY) <= 24
      ) {
        this.resetCamera();
        this.lastTapMs = 0;
      } else {
        this.lastTapMs = now;
        this.lastTapX = e.clientX;
        this.lastTapY = e.clientY;
      }
    }

    this.activePointers.delete(e.pointerId);

    if (this.activePointers.size === 1) {
      const [remId, remPos] = this.activePointers.entries().next().value as [
        number,
        { x: number; y: number },
      ];
      this.activePointerId = remId;
      this.dragMode = 'orbit';
      this.lastPointerX = remPos.x;
      this.lastPointerY = remPos.y;
      this.tapMoved = true;
    } else if (this.activePointers.size >= 2) {
      this.dragMode = 'pinch';
      this.seedPinchFromPointers();
    } else {
      this.activePointerId = null;
      this.dragMode = null;
      this.lastPinchDist = 0;
    }
  };

  private readonly onWheel = (e: WheelEvent): void => {
    if (this.destroyed) return;
    e.preventDefault();
    const radius = Math.max(20, this.atlas.ctVolume.geometry.radiusMm);
    const zoomFactor = Math.exp(e.deltaY * 0.0012);
    this.camera.distance = Math.max(
      radius * 0.45,
      Math.min(radius * 12.0, this.camera.distance * zoomFactor),
    );
    this.lastInteractionMs = performance.now();
    this.resetAccumulation(true);
  };

  private readonly onDoubleClick = (): void => {
    if (this.destroyed) return;
    this.resetCamera();
  };

  private readonly onContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private attachEvents(): void {
    this.canvas.style.touchAction = 'none';
    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    this.canvas.addEventListener('pointermove', this.onPointerMove);
    this.canvas.addEventListener('pointerup', this.onPointerUp);
    this.canvas.addEventListener('pointercancel', this.onPointerUp);
    this.canvas.addEventListener('wheel', this.onWheel, { passive: false });
    this.canvas.addEventListener('dblclick', this.onDoubleClick);
    this.canvas.addEventListener('contextmenu', this.onContextMenu);

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        if (!this.destroyed) {
          this.resize();
        }
      });
      this.resizeObserver.observe(this.canvas);
    }
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.stop();

    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    this.canvas.removeEventListener('pointermove', this.onPointerMove);
    this.canvas.removeEventListener('pointerup', this.onPointerUp);
    this.canvas.removeEventListener('pointercancel', this.onPointerUp);
    this.canvas.removeEventListener('wheel', this.onWheel);
    this.canvas.removeEventListener('dblclick', this.onDoubleClick);
    this.canvas.removeEventListener('contextmenu', this.onContextMenu);

    this.resizeObserver?.disconnect();
    this.resizeObserver = null;

    this.destroyRenderTargets();
    this.blueNoiseTex.destroy();
    this.ptUniformBuffer.destroy();
    this.svgfUniformBuffers[0].destroy();
    this.svgfUniformBuffers[1].destroy();
    this.svgfUniformBuffers[2].destroy();
    this.tonemapUniformBuffer.destroy();

    try {
      this.canvasContext.unconfigure();
    } catch {
      // Ignore if context already lost
    }
  }
}
