import type { RenderParams, Vec3 } from '../core/types';
import { mat4Identity, mat4Multiply } from '../core/math';
import type { WebGPUContext } from '../gpu/webgpuContext';
import type { BrickAtlasGPU } from '../gpu/brickAtlas';
import mprWgsl from '../shaders/mpr.wgsl?raw';

export type MprPlane = 'axial' | 'coronal' | 'sagittal';

export interface MprCallbacks {
  onCrosshairChange: (uvw: Vec3) => void;
  onWindowLevelChange: (wc: number, ww: number) => void;
  onHoverProbe: (uvw: Vec3 | null) => void;
  onWandSample?: (uvw: Vec3, isNegative: boolean) => void;
  onSeedLesion?: (uvw: Vec3) => void;
}

export interface AxialDisplayProjection {
  widthPx: number;
  heightPx: number;
  pixelsPerMm: number;
  uvToPx: (u: number, v: number) => [number, number];
}

const PLANES: readonly MprPlane[] = ['axial', 'coronal', 'sagittal'] as const;

const PLANE_INDEX: Record<MprPlane, number> = {
  axial: 0,
  coronal: 1,
  sagittal: 2,
};

const UNIFORM_BUFFER_SIZE = 256; // 64 x 4-byte words, strictly 16-byte aligned

type DragMode = 'none' | 'crosshair' | 'windowLevel' | 'sliceScroll';

interface PlaneInteractionState {
  dragMode: DragMode;
  activePointerId: number | null;
  pointers: Map<number, { x: number; y: number }>;
  lastTwoFingerY: number;
  startX: number;
  startY: number;
  startWc: number;
  startWw: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export class MprRenderer {
  private readonly ctx: WebGPUContext;
  private readonly canvases: Record<MprPlane, HTMLCanvasElement>;
  private readonly gpuContexts: Record<MprPlane, GPUCanvasContext>;
  private atlas: BrickAtlasGPU;
  private readonly callbacks: MprCallbacks;

  private readonly pipeline: GPURenderPipeline;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly uniformBuffers: Record<MprPlane, GPUBuffer>;
  private bindGroups: Record<MprPlane, GPUBindGroup>;

  private readonly uniformStaging = new ArrayBuffer(UNIFORM_BUFFER_SIZE);
  private readonly uniformF32 = new Float32Array(this.uniformStaging);
  private readonly uniformU32 = new Uint32Array(this.uniformStaging);

  private readonly interaction: Record<MprPlane, PlaneInteractionState> = {
    axial: {
      dragMode: 'none',
      activePointerId: null,
      pointers: new Map(),
      lastTwoFingerY: 0,
      startX: 0,
      startY: 0,
      startWc: 40,
      startWw: 400,
    },
    coronal: {
      dragMode: 'none',
      activePointerId: null,
      pointers: new Map(),
      lastTwoFingerY: 0,
      startX: 0,
      startY: 0,
      startWc: 40,
      startWw: 400,
    },
    sagittal: {
      dragMode: 'none',
      activePointerId: null,
      pointers: new Map(),
      lastTwoFingerY: 0,
      startX: 0,
      startY: 0,
      startWc: 40,
      startWw: 400,
    },
  };

  private readonly cleanupListeners: Array<() => void> = [];
  private destroyed = false;
  private seedMode = false;

  private params: RenderParams = {
    renderMode: 'pathtrace',
    presetId: 'ct-cinematic-thorax',
    densityScale: 0.085,
    exposure: 1.0,
    brdfWeight: 0.62,
    anisotropyG: 0.35,
    lightAzimuthDeg: 45,
    lightElevationDeg: 35,
    ambientIntensity: 0.35,
    keyLightIntensity: 1.5,
    denoiserEnabled: true,
    petEnabled: false,
    petOpacity: 0.65,
    petSuvMin: 1.5,
    petSuvMax: 12.0,
    segEnabled: false,
    segOpacity: 0.75,
    segMaskMode: 'overlay',
    segOrganOpacity: {},
    clipBox: { min: [0, 0, 0], max: [1, 1, 1] },
    cutawayMode: 'none',
    cutPlaneShading: true,
    tfThresholdShift: 0,
    tfOpacityGain: 1,
    customTfPoints: null,
    segVisibility: {},
    softPosteriorsEnabled: false,
    softPosteriorWeights: [1, 1, 1, 1],
    geometryBoost: { vesselness: 0, sheetness: 0, blobness: 0, edgeGlass: 0 },
    wand: {
      enabled: false,
      hasPositive: false,
      hasNegative: false,
      specificity: 0.55,
      glassContext: true,
      positiveFeatA: [0.5, 0.5, 0.5, 0.5],
      positiveFeatB: [0.5, 0.5, 0.5, 0.5],
      negativeFeatA: [0.5, 0.5, 0.5, 0.5],
      negativeFeatB: [0.5, 0.5, 0.5, 0.5],
      positiveUvw: null,
      negativeUvw: null,
    },
    mprWindowCenter: 40,
    mprWindowWidth: 400,
    mprCrosshairUvw: [0.5, 0.5, 0.5],
    mprSlabMm: 0,
    mprBlendMode: 'slice',
  };

  constructor(
    ctx: WebGPUContext,
    canvases: Record<MprPlane, HTMLCanvasElement>,
    atlas: BrickAtlasGPU,
    callbacks: MprCallbacks,
  ) {
    this.ctx = ctx;
    this.canvases = canvases;
    this.atlas = atlas;
    this.callbacks = callbacks;

    const { device, preferredFormat } = ctx;

    // Configure all 3 WebGPU canvas contexts
    const gpuContexts = {} as Record<MprPlane, GPUCanvasContext>;
    for (const plane of PLANES) {
      const canvas = canvases[plane];
      const context = canvas.getContext('webgpu');
      if (!context) {
        throw new Error(`Failed to acquire WebGPU canvas context for MPR plane "${plane}".`);
      }
      context.configure({
        device,
        format: preferredFormat,
        alphaMode: 'opaque',
      });
      gpuContexts[plane] = context;
    }
    this.gpuContexts = gpuContexts;

    // Explicit bind group layout matching src/shaders/mpr.wgsl
    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'mpr-bind-group-layout',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: UNIFORM_BUFFER_SIZE },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '3d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'uint', viewDimension: '3d' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '3d' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'uint', viewDimension: '3d' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
        {
          binding: 8,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '3d' },
        },
      ],
    });

    const shaderModule = device.createShaderModule({
      label: 'mpr-shader-module',
      code: mprWgsl,
    });

    this.pipeline = device.createRenderPipeline({
      label: 'mpr-render-pipeline',
      layout: device.createPipelineLayout({
        label: 'mpr-pipeline-layout',
        bindGroupLayouts: [this.bindGroupLayout],
      }),
      vertex: {
        module: shaderModule,
        entryPoint: 'vertMain',
      },
      fragment: {
        module: shaderModule,
        entryPoint: 'fragMain',
        targets: [{ format: preferredFormat }],
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none',
      },
    });

    // Dedicated uniform buffer per plane so all 3 passes can encode in one command buffer
    const uniformBuffers = {} as Record<MprPlane, GPUBuffer>;
    for (const plane of PLANES) {
      uniformBuffers[plane] = device.createBuffer({
        label: `mpr-uniforms-${plane}`,
        size: UNIFORM_BUFFER_SIZE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    this.uniformBuffers = uniformBuffers;

    this.bindGroups = this.createBindGroups();
    this.resizeAll();
    this.attachInteractions();
  }

  private createBindGroups(): Record<MprPlane, GPUBindGroup> {
    const { device } = this.ctx;
    const atlasView = this.atlas.atlasTexture.createView({ dimension: '3d' });
    const pageTableView = this.atlas.pageTableTexture.createView({ dimension: '3d' });
    const petView = this.atlas.petTexture.createView({ dimension: '3d' });
    const segView = this.atlas.segTexture.createView({ dimension: '3d' });
    const segSmoothView = this.atlas.segSmoothTexture.createView({ dimension: '3d' });
    const petLutView = this.atlas.petLutTexture.createView({ dimension: '2d' });

    const groups = {} as Record<MprPlane, GPUBindGroup>;
    for (const plane of PLANES) {
      groups[plane] = device.createBindGroup({
        label: `mpr-bind-group-${plane}`,
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffers[plane] } },
          { binding: 1, resource: atlasView },
          { binding: 2, resource: pageTableView },
          { binding: 3, resource: petView },
          { binding: 4, resource: segView },
          { binding: 5, resource: petLutView },
          { binding: 6, resource: { buffer: this.atlas.segPaletteBuffer } },
          { binding: 7, resource: this.atlas.linearSampler },
          { binding: 8, resource: segSmoothView },
        ],
      });
    }
    return groups;
  }

  public setSeedMode(enabled: boolean): void {
    this.seedMode = enabled;
    for (const plane of PLANES) {
      this.canvases[plane].style.cursor = enabled ? 'crosshair' : '';
    }
  }

  public getAxialDisplayProjection(): AxialDisplayProjection | null {
    const ctVol = this.atlas.ctVolume;
    if (!ctVol) return null;
    const canvas = this.canvases.axial;
    const widthPx = canvas.clientWidth;
    const heightPx = canvas.clientHeight;
    if (widthPx <= 0 || heightPx <= 0) return null;

    const dims = ctVol.geometry.dimensions;
    const spacing = ctVol.geometry.spacingMm;
    const physX = Math.max(1e-3, dims[0] * spacing[0]);
    const physY = Math.max(1e-3, dims[1] * spacing[1]);
    const physAspect = physX / Math.max(physY, 1e-4);
    const canvasAspect = widthPx / Math.max(heightPx, 1e-4);
    const scaleX = canvasAspect > physAspect ? canvasAspect / physAspect : 1.0;
    const scaleY = canvasAspect > physAspect ? 1.0 : physAspect / Math.max(canvasAspect, 1e-4);
    const pixelsPerMm = widthPx / (physX * scaleX);

    return {
      widthPx,
      heightPx,
      pixelsPerMm,
      uvToPx: (u: number, v: number): [number, number] => [
        (0.5 + (u - 0.5) / scaleX) * widthPx,
        (0.5 + (v - 0.5) / scaleY) * heightPx,
      ],
    };
  }

  public setAtlas(atlas: BrickAtlasGPU): void {
    if (this.destroyed) return;
    this.atlas = atlas;
    this.rebuildBindGroup();
  }

  public rebuildBindGroup(): void {
    if (this.destroyed) return;
    this.bindGroups = this.createBindGroups();
  }

  public setParams(params: RenderParams): void {
    this.params = {
      ...params,
      cutawayMode: params.cutawayMode ?? 'none',
      cutPlaneShading: params.cutPlaneShading ?? true,
      tfThresholdShift: params.tfThresholdShift ?? 0,
      tfOpacityGain: params.tfOpacityGain ?? 1,
      customTfPoints: params.customTfPoints
        ? params.customTfPoints.map((pt) => ({
            scalar: pt.scalar,
            color: [pt.color[0], pt.color[1], pt.color[2]] as Vec3,
            opacity: pt.opacity,
            roughness: pt.roughness,
          }))
        : null,
      segVisibility: { ...(params.segVisibility ?? {}) },
      segMaskMode: params.segMaskMode ?? 'overlay',
      segOrganOpacity: { ...(params.segOrganOpacity ?? {}) },
      softPosteriorsEnabled: params.softPosteriorsEnabled ?? false,
      softPosteriorWeights: [
        params.softPosteriorWeights?.[0] ?? 1,
        params.softPosteriorWeights?.[1] ?? 1,
        params.softPosteriorWeights?.[2] ?? 1,
        params.softPosteriorWeights?.[3] ?? 1,
      ],
      geometryBoost: {
        vesselness: params.geometryBoost?.vesselness ?? 0,
        sheetness: params.geometryBoost?.sheetness ?? 0,
        blobness: params.geometryBoost?.blobness ?? 0,
        edgeGlass: params.geometryBoost?.edgeGlass ?? 0,
      },
      wand: {
        enabled: params.wand?.enabled ?? false,
        hasPositive: params.wand?.hasPositive ?? false,
        hasNegative: params.wand?.hasNegative ?? false,
        specificity: params.wand?.specificity ?? 0.55,
        glassContext: params.wand?.glassContext ?? true,
        positiveFeatA: [...(params.wand?.positiveFeatA ?? [0.5, 0.5, 0.5, 0.5])] as [
          number,
          number,
          number,
          number,
        ],
        positiveFeatB: [...(params.wand?.positiveFeatB ?? [0.5, 0.5, 0.5, 0.5])] as [
          number,
          number,
          number,
          number,
        ],
        negativeFeatA: [...(params.wand?.negativeFeatA ?? [0.5, 0.5, 0.5, 0.5])] as [
          number,
          number,
          number,
          number,
        ],
        negativeFeatB: [...(params.wand?.negativeFeatB ?? [0.5, 0.5, 0.5, 0.5])] as [
          number,
          number,
          number,
          number,
        ],
        positiveUvw: params.wand?.positiveUvw ? ([...params.wand.positiveUvw] as Vec3) : null,
        negativeUvw: params.wand?.negativeUvw ? ([...params.wand.negativeUvw] as Vec3) : null,
      },
      mprCrosshairUvw: [
        clamp01(params.mprCrosshairUvw[0]),
        clamp01(params.mprCrosshairUvw[1]),
        clamp01(params.mprCrosshairUvw[2]),
      ],
      clipBox: {
        min: [...params.clipBox.min] as Vec3,
        max: [...params.clipBox.max] as Vec3,
      },
    };
  }

  public resizeAll(): void {
    if (this.destroyed) return;
    const dpr = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
    for (const plane of PLANES) {
      const canvas = this.canvases[plane];
      const cssW = canvas.clientWidth;
      const cssH = canvas.clientHeight;
      if (cssW <= 0 || cssH <= 0) continue;
      const targetW = Math.max(1, Math.round(cssW * dpr));
      const targetH = Math.max(1, Math.round(cssH * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
    }
  }

  public renderAll(): void {
    if (this.destroyed) return;

    const { device } = this.ctx;
    const dpr = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
    const ctVol = this.atlas.ctVolume;
    const petVol = this.atlas.petVolume;
    const segVol = this.atlas.segVolume;

    const hasVolume = ctVol !== null ? 1 : 0;
    const volumeDims: Vec3 = this.atlas.volumeDims;
    const spacingMm: Vec3 = this.atlas.effectiveSpacingMm;
    const emptyScalar = ctVol
      ? ctVol.modality === 'CT'
        ? -1024.0
        : ctVol.scalarMin
      : -1024.0;

    // Patient-space co-registration transforms: CT UVW -> World (mm) -> PET/SEG UVW
    const ctUvwToPetUvw =
      ctVol && petVol
        ? mat4Multiply(petVol.geometry.worldToUvw, ctVol.geometry.uvwToWorld)
        : mat4Identity();
    const ctUvwToSegUvw =
      ctVol && segVol
        ? mat4Multiply(segVol.geometry.worldToUvw, ctVol.geometry.uvwToWorld)
        : mat4Identity();

    const blendModeInt =
      this.params.mprBlendMode === 'mip' ? 1 : this.params.mprBlendMode === 'minip' ? 2 : 0;
    const petEnabledInt = this.params.petEnabled && petVol !== null ? 1 : 0;
    const segEnabledInt = this.params.segEnabled && segVol !== null ? 1 : 0;

    const encoder = device.createCommandEncoder({ label: 'mpr-render-all' });
    let renderedAny = false;

    for (const plane of PLANES) {
      const canvas = this.canvases[plane];
      if (
        canvas.clientWidth === 0 ||
        canvas.clientHeight === 0 ||
        canvas.width < 1 ||
        canvas.height < 1
      ) {
        continue;
      }
      renderedAny = true;

      // Pack 256-byte uniform struct matching MprUniforms in mpr.wgsl
      const f32 = this.uniformF32;
      const u32 = this.uniformU32;

      f32.set(ctUvwToPetUvw, 0);
      f32.set(ctUvwToSegUvw, 16);

      f32[32] = Math.max(1, volumeDims[0]);
      f32[33] = Math.max(1, volumeDims[1]);
      f32[34] = Math.max(1, volumeDims[2]);
      f32[35] = this.atlas.huShift;

      f32[36] = Math.max(1e-3, spacingMm[0]);
      f32[37] = Math.max(1e-3, spacingMm[1]);
      f32[38] = Math.max(1e-3, spacingMm[2]);
      f32[39] = emptyScalar;

      f32[40] = Math.max(1, this.atlas.gridDims[0]);
      f32[41] = Math.max(1, this.atlas.gridDims[1]);
      f32[42] = Math.max(1, this.atlas.gridDims[2]);
      f32[43] = this.params.mprWindowCenter;

      f32[44] = Math.max(1, this.atlas.atlasBrickDims[0]);
      f32[45] = Math.max(1, this.atlas.atlasBrickDims[1]);
      f32[46] = Math.max(1, this.atlas.atlasBrickDims[2]);
      f32[47] = Math.max(1, this.params.mprWindowWidth);

      f32[48] = this.params.mprCrosshairUvw[0];
      f32[49] = this.params.mprCrosshairUvw[1];
      f32[50] = this.params.mprCrosshairUvw[2];
      f32[51] = Math.max(0, this.params.mprSlabMm);

      f32[52] = canvas.width;
      f32[53] = canvas.height;
      f32[54] = dpr;
      f32[55] = this.params.petOpacity;

      f32[56] = this.params.petSuvMin;
      f32[57] = this.params.petSuvMax;
      f32[58] = this.params.segOpacity;
      u32[59] = PLANE_INDEX[plane];

      u32[60] = blendModeInt;
      u32[61] = petEnabledInt;
      u32[62] = segEnabledInt;
      u32[63] = hasVolume;

      device.queue.writeBuffer(this.uniformBuffers[plane], 0, this.uniformStaging);

      const textureView = this.gpuContexts[plane].getCurrentTexture().createView();
      const pass = encoder.beginRenderPass({
        label: `mpr-pass-${plane}`,
        colorAttachments: [
          {
            view: textureView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0.032, g: 0.035, b: 0.044, a: 1.0 },
          },
        ],
      });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroups[plane]);
      pass.draw(3, 1, 0, 0);
      pass.end();
    }

    if (renderedAny) {
      device.queue.submit([encoder.finish()]);
    }
  }

  /**
   * Exact mirror of mpr.wgsl aspect-ratio & slice mapping so mouse clicks,
   * crosshair dragging, and hover telemetry match rendered pixels 1:1.
   */
  private screenToUvw(
    plane: MprPlane,
    clientX: number,
    clientY: number,
    clampToSlice: boolean,
  ): Vec3 | null {
    const ctVol = this.atlas.ctVolume;
    if (!ctVol) return null;

    const canvas = this.canvases[plane];
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    const screenU = (clientX - rect.left) / rect.width;
    const screenV = (clientY - rect.top) / rect.height;

    const dims = ctVol.geometry.dimensions;
    const spacing = ctVol.geometry.spacingMm;
    const physX = Math.max(1e-3, dims[0] * spacing[0]);
    const physY = Math.max(1e-3, dims[1] * spacing[1]);
    const physZ = Math.max(1e-3, dims[2] * spacing[2]);

    let extX: number;
    let extY: number;
    if (plane === 'axial') {
      extX = physX;
      extY = physY;
    } else if (plane === 'coronal') {
      extX = physX;
      extY = physZ;
    } else {
      extX = physY;
      extY = physZ;
    }

    const physAspect = extX / Math.max(extY, 1e-4);
    const canvasAspect = rect.width / Math.max(rect.height, 1e-4);
    const scaleX = canvasAspect > physAspect ? canvasAspect / physAspect : 1.0;
    const scaleY = canvasAspect > physAspect ? 1.0 : physAspect / Math.max(canvasAspect, 1e-4);

    const planeU = 0.5 + (screenU - 0.5) * scaleX;
    const planeV = 0.5 + (screenV - 0.5) * scaleY;

    if (!clampToSlice && (planeU < 0 || planeU > 1 || planeV < 0 || planeV > 1)) {
      return null;
    }

    const pu = clamp01(planeU);
    const pv = clamp01(planeV);
    const cross = this.params.mprCrosshairUvw;

    if (plane === 'axial') {
      return [pu, pv, cross[2]];
    } else if (plane === 'coronal') {
      return [pu, cross[1], 1.0 - pv];
    } else {
      return [cross[0], pu, 1.0 - pv];
    }
  }

  private attachInteractions(): void {
    for (const plane of PLANES) {
      const canvas = this.canvases[plane];
      const state = this.interaction[plane];
      canvas.style.touchAction = 'none';

      const onContextMenu = (e: MouseEvent): void => {
        e.preventDefault();
      };

      const onWheel = (e: WheelEvent): void => {
        e.preventDefault();
        const ctVol = this.atlas.ctVolume;
        if (!ctVol) return;

        const dims = ctVol.geometry.dimensions;
        const axis = plane === 'axial' ? 2 : plane === 'coronal' ? 1 : 0;
        const sliceCount = Math.max(1, dims[axis]);
        const step = 1.0 / sliceCount;

        // Smooth wheel stepping: 1 slice per discrete notch, scaled for fine trackpads
        const absDelta = Math.abs(e.deltaY);
        const multiplier = absDelta >= 40 ? Math.max(1, Math.round(absDelta / 100)) : 1;
        const dir = e.deltaY > 0 ? 1 : e.deltaY < 0 ? -1 : 0;
        if (dir === 0) return;

        const next: Vec3 = [
          this.params.mprCrosshairUvw[0],
          this.params.mprCrosshairUvw[1],
          this.params.mprCrosshairUvw[2],
        ];
        next[axis] = clamp01(next[axis] + dir * step * multiplier);
        this.params.mprCrosshairUvw = next;
        this.callbacks.onCrosshairChange(next);

        const hovered = this.screenToUvw(plane, e.clientX, e.clientY, false);
        this.callbacks.onHoverProbe(hovered);
      };

      const onPointerDown = (e: PointerEvent): void => {
        state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

        // Two-finger touch drag scrolls slices smoothly on mobile/tablet
        if (state.pointers.size >= 2) {
          e.preventDefault();
          state.dragMode = 'sliceScroll';
          state.activePointerId = null;
          const pts = Array.from(state.pointers.values());
          state.lastTwoFingerY = (pts[0].y + pts[1].y) * 0.5;
          try {
            canvas.setPointerCapture(e.pointerId);
          } catch {
            // Ignore synthetic events
          }
          return;
        }

        // 1-Click Seeded 3D Lesion Isolation mode
        if (this.seedMode && e.button === 0) {
          e.preventDefault();
          const uvw = this.screenToUvw(plane, e.clientX, e.clientY, true);
          if (uvw) {
            this.params.mprCrosshairUvw = uvw;
            this.callbacks.onCrosshairChange(uvw);
            this.callbacks.onHoverProbe(uvw);
            this.callbacks.onSeedLesion?.(uvw);
          }
          return;
        }

        // Zero-Shot Tissue Wand pick mode: click = positive prototype, Alt/Shift+click = negative exclude
        if (this.params.wand.enabled && e.button === 0) {
          e.preventDefault();
          const uvw = this.screenToUvw(plane, e.clientX, e.clientY, true);
          if (uvw) {
            const isNegative = e.altKey || e.shiftKey;
            this.params.mprCrosshairUvw = uvw;
            this.callbacks.onCrosshairChange(uvw);
            this.callbacks.onHoverProbe(uvw);
            this.callbacks.onWandSample?.(uvw, isNegative);
          }
          return;
        }

        if (e.button === 2 || (e.button === 0 && e.altKey)) {
          e.preventDefault();
          state.dragMode = 'windowLevel';
          state.activePointerId = e.pointerId;
          state.startX = e.clientX;
          state.startY = e.clientY;
          state.startWc = this.params.mprWindowCenter;
          state.startWw = this.params.mprWindowWidth;
          canvas.setPointerCapture(e.pointerId);
        } else if (e.button === 0) {
          e.preventDefault();
          state.dragMode = 'crosshair';
          state.activePointerId = e.pointerId;
          canvas.setPointerCapture(e.pointerId);
          const uvw = this.screenToUvw(plane, e.clientX, e.clientY, true);
          if (uvw) {
            this.params.mprCrosshairUvw = uvw;
            this.callbacks.onCrosshairChange(uvw);
            this.callbacks.onHoverProbe(uvw);
          }
        }
      };

      const onPointerMove = (e: PointerEvent): void => {
        if (state.pointers.has(e.pointerId)) {
          state.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        }

        if (state.dragMode === 'sliceScroll' && state.pointers.size >= 2) {
          const ctVol = this.atlas.ctVolume;
          if (!ctVol) return;
          const pts = Array.from(state.pointers.values());
          const curY = (pts[0].y + pts[1].y) * 0.5;
          const dy = curY - state.lastTwoFingerY;
          state.lastTwoFingerY = curY;

          if (Math.abs(dy) < 0.25) return;
          const axis = plane === 'axial' ? 2 : plane === 'coronal' ? 1 : 0;
          const spanPx = Math.max(140, canvas.clientHeight * 0.85);
          const deltaUvw = dy / spanPx;

          const next: Vec3 = [
            this.params.mprCrosshairUvw[0],
            this.params.mprCrosshairUvw[1],
            this.params.mprCrosshairUvw[2],
          ];
          next[axis] = clamp01(next[axis] + deltaUvw);
          this.params.mprCrosshairUvw = next;
          this.callbacks.onCrosshairChange(next);
          return;
        }

        if (state.dragMode === 'crosshair' && state.activePointerId === e.pointerId) {
          const uvw = this.screenToUvw(plane, e.clientX, e.clientY, true);
          if (uvw) {
            this.params.mprCrosshairUvw = uvw;
            this.callbacks.onCrosshairChange(uvw);
            this.callbacks.onHoverProbe(uvw);
          }
          return;
        }

        if (state.dragMode === 'windowLevel' && state.activePointerId === e.pointerId) {
          const dx = e.clientX - state.startX;
          const dy = e.clientY - state.startY;
          const wwSensitivity = Math.max(1.5, state.startWw * 0.004);
          const wcSensitivity = Math.max(1.0, state.startWw * 0.003);
          const nextWw = Math.max(1, Math.round(state.startWw + dx * wwSensitivity));
          const nextWc = Math.round(state.startWc - dy * wcSensitivity);
          this.params.mprWindowWidth = nextWw;
          this.params.mprWindowCenter = nextWc;
          this.callbacks.onWindowLevelChange(nextWc, nextWw);
          return;
        }

        // Passive hover readout
        const hovered = this.screenToUvw(plane, e.clientX, e.clientY, false);
        this.callbacks.onHoverProbe(hovered);
      };

      const endDrag = (e: PointerEvent): void => {
        state.pointers.delete(e.pointerId);
        if (canvas.hasPointerCapture(e.pointerId)) {
          canvas.releasePointerCapture(e.pointerId);
        }
        if (state.pointers.size === 0) {
          state.dragMode = 'none';
          state.activePointerId = null;
        } else if (state.dragMode === 'sliceScroll' && state.pointers.size < 2) {
          // Wait until all fingers lift so releasing a 2-finger scroll doesn't jump crosshair
          state.dragMode = 'none';
          state.activePointerId = null;
        } else if (state.activePointerId === e.pointerId) {
          state.dragMode = 'none';
          state.activePointerId = null;
        }
      };

      const onPointerLeave = (): void => {
        if (state.dragMode === 'none') {
          this.callbacks.onHoverProbe(null);
        }
      };

      canvas.addEventListener('contextmenu', onContextMenu);
      canvas.addEventListener('wheel', onWheel, { passive: false });
      canvas.addEventListener('pointerdown', onPointerDown);
      canvas.addEventListener('pointermove', onPointerMove);
      canvas.addEventListener('pointerup', endDrag);
      canvas.addEventListener('pointercancel', endDrag);
      canvas.addEventListener('pointerleave', onPointerLeave);

      this.cleanupListeners.push(() => {
        canvas.removeEventListener('contextmenu', onContextMenu);
        canvas.removeEventListener('wheel', onWheel);
        canvas.removeEventListener('pointerdown', onPointerDown);
        canvas.removeEventListener('pointermove', onPointerMove);
        canvas.removeEventListener('pointerup', endDrag);
        canvas.removeEventListener('pointercancel', endDrag);
        canvas.removeEventListener('pointerleave', onPointerLeave);
      });
    }
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;

    for (const cleanup of this.cleanupListeners) {
      cleanup();
    }
    this.cleanupListeners.length = 0;

    for (const plane of PLANES) {
      this.uniformBuffers[plane].destroy();
      this.gpuContexts[plane].unconfigure();
    }
  }
}
