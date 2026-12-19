/**
 * Shared Core Types for Kinesis WebGPU Volumetric DICOM Workstation
 * Strict patient-space (mm, LPS) geometry, multi-volume fusion, brick virtualization, and clinical telemetry.
 */

export type Modality = 'CT' | 'PT' | 'MR' | 'SEG' | 'RTSTRUCT' | 'RTDOSE' | 'OTHER';

export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];
/** Column-major 4x4 matrix (WGSL mat4x4<f32> layout) */
export type Mat4 = Float32Array;

export interface SliceHeaderMetadata {
  /** Unique handle or index in source */
  id: string;
  fileName: string;
  studyInstanceUID: string;
  seriesInstanceUID: string;
  sopInstanceUID: string;
  frameOfReferenceUID: string;
  modality: Modality;
  patientName: string;
  patientId: string;
  studyDate: string;
  studyDescription: string;
  seriesDescription: string;
  seriesNumber: number;
  instanceNumber: number;
  rows: number;
  columns: number;
  bitsAllocated: number;
  bitsStored: number;
  highBit: number;
  pixelRepresentation: 0 | 1; // 0 = unsigned, 1 = signed two's complement
  samplesPerPixel: number;
  photometricInterpretation: string;
  transferSyntaxUID: string;
  pixelSpacing: [number, number]; // [rowSpacingMm, colSpacingMm]
  sliceThickness: number;
  imagePositionPatient: Vec3; // LPS mm
  imageOrientationPatient: [number, number, number, number, number, number]; // [rowX, rowY, rowZ, colX, colY, colZ]
  rescaleSlope: number;
  rescaleIntercept: number;
  windowCenter: number;
  windowWidth: number;
  /** Byte offset of PixelData (7FE0,0010) in raw buffer, or -1 if unknown */
  pixelDataOffset: number;
  pixelDataLength: number;
  /** PET-specific tags for QIBA SUVbw/SUVlbm calibration */
  pet?: PetSliceMetadata;
}

export interface PetSliceMetadata {
  units: string; // 'BQML' | 'CNTS' | 'GML' | 'PROPCNTS'
  suvType?: string; // 'BW' | 'LBM' | 'BSA'
  patientWeightKg?: number;
  patientHeightM?: number;
  patientSex?: string;
  seriesTime?: string;
  acquisitionTime?: string;
  radiopharmaceuticalStartTime?: string;
  radionuclideTotalDoseBq?: number;
  radionuclideHalfLifeSec?: number;
  decayCorrection?: string; // 'START' | 'ADMIN' | 'NONE'
  decayFactor?: number;
  frameReferenceTimeMs?: number;
  /** Philips private tags (7053,1000) SUV scale factor & (7053,1009) activity scale */
  philipsSuvScaleFactor?: number;
  philipsActivityScaleFactor?: number;
  /** Computed multiplier: SUV = (storedPixel * rescaleSlope + rescaleIntercept) * suvFactor */
  computedSuvFactor?: number;
  suvWarning?: string;
}

export interface VolumeGeometry {
  /** Voxel dimensions [nx, ny, nz] */
  dimensions: Vec3;
  /** Physical spacing in mm [sx, sy, sz] */
  spacingMm: Vec3;
  /** Origin of voxel (0,0,0) in LPS patient mm */
  originMm: Vec3;
  /** Direction cosines (3x3 orthonormal basis: X=rowDir, Y=colDir, Z=sliceNormal) */
  direction: [Vec3, Vec3, Vec3];
  /** Column-major 4x4: voxel IJK -> patient LPS (mm) */
  ijkToWorld: Mat4;
  /** Column-major 4x4: patient LPS (mm) -> normalized texture UVW [0,1]^3 */
  worldToUvw: Mat4;
  /** Column-major 4x4: normalized texture UVW [0,1]^3 -> patient LPS (mm) */
  uvwToWorld: Mat4;
  /** Physical bounding box in patient mm */
  boundsMinMm: Vec3;
  boundsMaxMm: Vec3;
  /** Center of volume in patient mm */
  centerMm: Vec3;
  /** Bounding sphere radius in mm */
  radiusMm: number;
}

export interface VolumeData {
  id: string;
  label: string;
  modality: Modality;
  studyInstanceUID: string;
  seriesInstanceUID: string;
  studyDate: string;
  patientName: string;
  patientId: string;
  geometry: VolumeGeometry;
  /**
   * Calibrated scalar values in physical units:
   * - CT: Hounsfield Units (HU), Float32Array or Int16Array
   * - PT: SUVbw (g/mL), Float32Array
   * - MR: calibrated signal intensity, Float32Array
   * - SEG: integer organ/lesion labels (Uint8Array)
   */
  scalars: Float32Array | Int16Array | Uint8Array;
  scalarMin: number;
  scalarMax: number;
  defaultWindowCenter: number;
  defaultWindowWidth: number;
  /** Optional PET calibration summary & overrides */
  petCalibration?: {
    units: string;
    patientWeightKg: number;
    injectedDoseMBq: number;
    decayMinutes: number;
    halfLifeSec: number;
    suvFactor: number;
    warning?: string;
  };
  /** Optional per-label names/colors for SEG volumes */
  segmentLabels?: Array<{
    id: number;
    name: string;
    color: Vec3;
    opacity: number;
    visible: boolean;
  }>;
  /** Metadata stats for UI telemetry */
  sliceCount: number;
  loadTimeMs: number;
  transferSyntaxSummary: string;
}

export interface StudyCollection {
  studyInstanceUID: string;
  patientName: string;
  patientId: string;
  studyDate: string;
  studyDescription: string;
  volumes: VolumeData[];
}

export interface TransferFunctionControlPoint {
  /** Scalar value in physical units (e.g., HU for CT, SUV for PET) */
  scalar: number;
  /** RGB in [0, 1] linear/sRGB */
  color: Vec3;
  /** Opacity / extinction density multiplier in [0, 1] */
  opacity: number;
  /** Roughness [0.05..1.0] for hybrid GGX BRDF on high-gradient boundaries */
  roughness?: number;
}

export interface TransferFunctionPreset {
  id: string;
  name: string;
  modality: Modality;
  description: string;
  /** Scalar mapping domain [min, max] mapped to 1D LUT [0, 1] */
  domainMin: number;
  domainMax: number;
  /** Extinction density scale (mm^-1) */
  densityScale: number;
  /** Hybrid scattering mix: 0 = pure volumetric HG, 1 = crisp gradient-weighted BRDF */
  brdfWeight: number;
  /** Henyey-Greenstein anisotropy g in (-0.9, 0.9) */
  anisotropyG: number;
  /** Default MPR window center / width */
  windowCenter: number;
  windowWidth: number;
  points: TransferFunctionControlPoint[];
}

export type CutawayMode = 'none' | 'half' | 'quad' | 'slab';

export type SegMaskMode = 'overlay' | 'isolate' | 'glass';

export interface ClipBox {
  min: Vec3; // normalized [0, 1]
  max: Vec3; // normalized [0, 1]
}

export interface GeometryBoostParams {
  vesselness: number; // [0..1] Frangi tubular vessel boost
  sheetness: number; // [0..1] cortical ribbon / membrane / dura boost
  blobness: number; // [0..1] nodule / lymph node / lesion boost
  edgeGlass: number; // [0..1] 2D gradient-magnitude boundary-only glass mode
}

export interface TissueWandParams {
  enabled: boolean;
  hasPositive: boolean;
  hasNegative: boolean;
  specificity: number; // [0.05..0.95] higher = tighter tissue match
  glassContext: boolean; // keep non-matching anatomy as 5% frosted glass
  positiveFeatA: Vec4;
  positiveFeatB: Vec4;
  negativeFeatA: Vec4;
  negativeFeatB: Vec4;
  positiveUvw: Vec3 | null;
  negativeUvw: Vec3 | null;
}

export interface RenderParams {
  renderMode: 'pathtrace' | 'dvr' | 'mip';
  presetId: string;
  densityScale: number;
  exposure: number;
  brdfWeight: number;
  anisotropyG: number;
  lightAzimuthDeg: number;
  lightElevationDeg: number;
  ambientIntensity: number;
  keyLightIntensity: number;
  denoiserEnabled: boolean;
  petEnabled: boolean;
  petOpacity: number;
  petSuvMin: number;
  petSuvMax: number;
  segEnabled: boolean;
  segOpacity: number;
  segMaskMode: SegMaskMode;
  segOrganOpacity: Record<number, number>;
  clipBox: ClipBox;
  /** Interactive surgical cutaway & clinical cross-section shading */
  cutawayMode: CutawayMode;
  cutPlaneShading: boolean;
  /** Interactive Transfer Function domain peeling & custom curve overrides */
  tfThresholdShift: number;
  tfOpacityGain: number;
  customTfPoints: TransferFunctionControlPoint[] | null;
  /** Per-segment show/hide toggles keyed by segment ID */
  segVisibility: Record<number, boolean>;
  /** Intentional Learned Tissue Spectra Engine (Layers 1, 2, 3) */
  softPosteriorsEnabled: boolean;
  softPosteriorWeights: Vec4;
  geometryBoost: GeometryBoostParams;
  wand: TissueWandParams;
  /** MPR state */
  mprWindowCenter: number;
  mprWindowWidth: number;
  mprCrosshairUvw: Vec3;
  mprSlabMm: number;
  mprBlendMode: 'slice' | 'mip' | 'minip';
}

export interface BrickAtlasStats {
  brickSize: number; // 32
  paddedBrickSize: number; // 34
  gridDims: Vec3; // [gx, gy, gz]
  totalBricks: number;
  allocatedBricks: number;
  culledEmptyBricks: number;
  atlasDims: Vec3;
  vramBytes: number;
  textureFormat: GPUTextureFormat;
  huShift: number;
}

export interface FrameTelemetry {
  fps: number;
  frameTimeMs: number;
  sampleCount: number;
  renderWidth: number;
  renderHeight: number;
  activeBricks: number;
  totalBricks: number;
  vramMB: number;
  gpuBackend: string;
  cursorWorldMm: Vec3 | null;
  cursorHu: number | null;
  cursorSuv: number | null;
  cursorSegLabel: string | null;
}
