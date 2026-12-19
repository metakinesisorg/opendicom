import type { TransferFunctionControlPoint, TransferFunctionPreset, Vec3 } from './types';

/**
 * Clinical CT & Oncology Cinematic Transfer Function Presets
 * Calibrated directly in Hounsfield Units (HU) for physically-based volumetric path tracing.
 */
export const CLINICAL_TF_PRESETS: TransferFunctionPreset[] = [
  {
    id: 'ct-cinematic-thorax',
    name: 'Cinematic Thorax & Oncology',
    modality: 'CT',
    description: 'Translucent soft tissue, crisp vascular/mediastinal structures, and ivory cortical bone.',
    domainMin: -1024,
    domainMax: 2048,
    densityScale: 0.085,
    brdfWeight: 0.62,
    anisotropyG: 0.35,
    windowCenter: 40,
    windowWidth: 400,
    points: [
      { scalar: -1024, color: [0.02, 0.03, 0.05], opacity: 0.0, roughness: 0.8 },
      { scalar: -750, color: [0.16, 0.24, 0.34], opacity: 0.0, roughness: 0.8 },
      { scalar: -520, color: [0.36, 0.44, 0.54], opacity: 0.012, roughness: 0.75 },
      { scalar: -180, color: [0.64, 0.45, 0.38], opacity: 0.015, roughness: 0.65 },
      { scalar: -40, color: [0.76, 0.34, 0.29], opacity: 0.06, roughness: 0.52 },
      { scalar: 45, color: [0.84, 0.28, 0.24], opacity: 0.16, roughness: 0.42 },
      { scalar: 140, color: [0.92, 0.42, 0.32], opacity: 0.32, roughness: 0.30 },
      { scalar: 260, color: [0.95, 0.86, 0.72], opacity: 0.58, roughness: 0.24 },
      { scalar: 650, color: [0.97, 0.94, 0.86], opacity: 0.88, roughness: 0.18 },
      { scalar: 1600, color: [1.0, 0.99, 0.96], opacity: 0.98, roughness: 0.14 },
    ],
  },
  {
    id: 'ct-cta-vascular',
    name: 'CTA Vascular & Bone',
    modality: 'CT',
    description: 'High-contrast angiography highlighting iodine-enhanced vessels and skeletal landmarks.',
    domainMin: -1024,
    domainMax: 2048,
    densityScale: 0.11,
    brdfWeight: 0.76,
    anisotropyG: 0.25,
    windowCenter: 100,
    windowWidth: 600,
    points: [
      { scalar: -1024, color: [0.0, 0.0, 0.0], opacity: 0.0, roughness: 0.8 },
      { scalar: 80, color: [0.45, 0.12, 0.10], opacity: 0.0, roughness: 0.5 },
      { scalar: 135, color: [0.82, 0.16, 0.14], opacity: 0.22, roughness: 0.28 },
      { scalar: 220, color: [0.95, 0.28, 0.20], opacity: 0.55, roughness: 0.22 },
      { scalar: 360, color: [0.96, 0.82, 0.64], opacity: 0.72, roughness: 0.20 },
      { scalar: 750, color: [0.98, 0.95, 0.88], opacity: 0.94, roughness: 0.16 },
      { scalar: 1800, color: [1.0, 1.0, 0.98], opacity: 1.0, roughness: 0.12 },
    ],
  },
  {
    id: 'ct-brain-parenchyma',
    name: 'CT Brain Parenchyma',
    modality: 'CT',
    description: 'Narrow-window brain parenchyma (-20..110 HU, 0.5 HU/bin) separating white/gray matter and contrast vessels while peeling away CSF and skull bone.',
    domainMin: -20,
    domainMax: 110,
    densityScale: 0.14,
    brdfWeight: 0.58,
    anisotropyG: 0.30,
    windowCenter: 38,
    windowWidth: 80,
    points: [
      { scalar: -20, color: [0.02, 0.03, 0.05], opacity: 0.0, roughness: 0.85 },
      { scalar: 14, color: [0.16, 0.22, 0.30], opacity: 0.0, roughness: 0.72 },
      { scalar: 24, color: [0.76, 0.68, 0.66], opacity: 0.18, roughness: 0.48 },
      { scalar: 31, color: [0.88, 0.82, 0.76], opacity: 0.38, roughness: 0.38 },
      { scalar: 36, color: [0.74, 0.56, 0.66], opacity: 0.50, roughness: 0.34 },
      { scalar: 46, color: [0.78, 0.50, 0.64], opacity: 0.60, roughness: 0.30 },
      { scalar: 58, color: [0.88, 0.34, 0.32], opacity: 0.74, roughness: 0.24 },
      { scalar: 88, color: [0.96, 0.52, 0.34], opacity: 0.84, roughness: 0.20 },
      { scalar: 98, color: [0.92, 0.72, 0.58], opacity: 0.22, roughness: 0.26 },
      { scalar: 105, color: [0.90, 0.86, 0.80], opacity: 0.0, roughness: 0.24 },
      { scalar: 110, color: [0.92, 0.90, 0.86], opacity: 0.0, roughness: 0.22 },
    ],
  },
  {
    id: 'ct-soft-tissue-only',
    name: 'Soft Tissue & Organs (Bone-Free)',
    modality: 'CT',
    description: 'Band-pass soft-tissue & visceral isolation (-160 to +280 HU, 1.7 HU/bin) dropping dense bone (>=245 HU) so organs and tumors behind ribs/skull are unobstructed.',
    domainMin: -160,
    domainMax: 280,
    densityScale: 0.095,
    brdfWeight: 0.58,
    anisotropyG: 0.34,
    windowCenter: 50,
    windowWidth: 320,
    points: [
      { scalar: -160, color: [0.02, 0.03, 0.05], opacity: 0.0, roughness: 0.85 },
      { scalar: -110, color: [0.34, 0.22, 0.20], opacity: 0.0, roughness: 0.72 },
      { scalar: -60, color: [0.68, 0.36, 0.30], opacity: 0.10, roughness: 0.54 },
      { scalar: 15, color: [0.80, 0.31, 0.27], opacity: 0.36, roughness: 0.42 },
      { scalar: 75, color: [0.88, 0.34, 0.28], opacity: 0.56, roughness: 0.34 },
      { scalar: 160, color: [0.92, 0.48, 0.36], opacity: 0.46, roughness: 0.32 },
      { scalar: 215, color: [0.84, 0.68, 0.58], opacity: 0.12, roughness: 0.36 },
      { scalar: 245, color: [0.86, 0.80, 0.74], opacity: 0.0, roughness: 0.30 },
      { scalar: 280, color: [0.90, 0.88, 0.84], opacity: 0.0, roughness: 0.24 },
    ],
  },
  {
    id: 'ct-lung-nodule',
    name: 'Lung Parenchyma & Nodules',
    modality: 'CT',
    description: 'Preserves pulmonary vascular tree and isolates solid/sub-solid lung nodules.',
    domainMin: -1024,
    domainMax: 2048,
    densityScale: 0.075,
    brdfWeight: 0.45,
    anisotropyG: 0.42,
    windowCenter: -600,
    windowWidth: 1500,
    points: [
      { scalar: -1024, color: [0.05, 0.08, 0.12], opacity: 0.0, roughness: 0.85 },
      { scalar: -880, color: [0.22, 0.36, 0.52], opacity: 0.015, roughness: 0.78 },
      { scalar: -650, color: [0.44, 0.62, 0.78], opacity: 0.08, roughness: 0.65 },
      { scalar: -350, color: [0.76, 0.62, 0.56], opacity: 0.22, roughness: 0.48 },
      { scalar: 0, color: [0.88, 0.46, 0.42], opacity: 0.38, roughness: 0.38 },
      { scalar: 300, color: [0.94, 0.91, 0.84], opacity: 0.65, roughness: 0.24 },
      { scalar: 1000, color: [0.98, 0.97, 0.94], opacity: 0.9, roughness: 0.18 },
    ],
  },
  {
    id: 'ct-bone-monochrome',
    name: 'Skeletal & Architectural',
    modality: 'CT',
    description: 'Clean sculptural bone & calcified lesion isolation with minimal soft-tissue clutter.',
    domainMin: -1024,
    domainMax: 2048,
    densityScale: 0.12,
    brdfWeight: 0.84,
    anisotropyG: 0.18,
    windowCenter: 350,
    windowWidth: 1800,
    points: [
      { scalar: -1024, color: [0.0, 0.0, 0.0], opacity: 0.0, roughness: 0.8 },
      { scalar: 160, color: [0.55, 0.48, 0.42], opacity: 0.0, roughness: 0.4 },
      { scalar: 240, color: [0.84, 0.76, 0.66], opacity: 0.26, roughness: 0.28 },
      { scalar: 480, color: [0.94, 0.90, 0.82], opacity: 0.72, roughness: 0.20 },
      { scalar: 1000, color: [0.99, 0.97, 0.93], opacity: 0.96, roughness: 0.14 },
      { scalar: 2000, color: [1.0, 1.0, 1.0], opacity: 1.0, roughness: 0.10 },
    ],
  },
  {
    id: 'ct-soft-tissue-mauve',
    name: 'Oncology Translucent Glass',
    modality: 'CT',
    description: 'Post-minimal translucent anatomical context designed to foreground glowing PET SUV and tumor masks.',
    domainMin: -1024,
    domainMax: 2048,
    densityScale: 0.06,
    brdfWeight: 0.52,
    anisotropyG: 0.45,
    windowCenter: 40,
    windowWidth: 350,
    points: [
      { scalar: -1024, color: [0.02, 0.02, 0.04], opacity: 0.0, roughness: 0.85 },
      { scalar: -400, color: [0.32, 0.34, 0.44], opacity: 0.0, roughness: 0.75 },
      { scalar: -80, color: [0.56, 0.50, 0.58], opacity: 0.022, roughness: 0.60 },
      { scalar: 50, color: [0.70, 0.62, 0.72], opacity: 0.055, roughness: 0.48 },
      { scalar: 240, color: [0.86, 0.84, 0.88], opacity: 0.24, roughness: 0.26 },
      { scalar: 700, color: [0.95, 0.94, 0.96], opacity: 0.65, roughness: 0.18 },
      { scalar: 1800, color: [1.0, 1.0, 1.0], opacity: 0.88, roughness: 0.14 },
    ],
  },
  {
    id: 'mr-whole-head',
    name: 'MRI Whole Head & Anatomy',
    modality: 'MR',
    description: 'Warm sculpted cranial surface with balanced translucency and controlled fat highlights for crisp facial and head landmarking.',
    domainMin: 0.0,
    domainMax: 1.0,
    densityScale: 0.092,
    brdfWeight: 0.68,
    anisotropyG: 0.30,
    windowCenter: 0.42,
    windowWidth: 0.86,
    points: [
      { scalar: 0.0, color: [0.02, 0.02, 0.03], opacity: 0.0, roughness: 0.85 },
      { scalar: 0.08, color: [0.24, 0.18, 0.18], opacity: 0.0, roughness: 0.72 },
      { scalar: 0.15, color: [0.66, 0.52, 0.46], opacity: 0.14, roughness: 0.50 },
      { scalar: 0.32, color: [0.78, 0.65, 0.57], opacity: 0.36, roughness: 0.38 },
      { scalar: 0.56, color: [0.82, 0.70, 0.62], opacity: 0.58, roughness: 0.30 },
      { scalar: 0.78, color: [0.85, 0.74, 0.66], opacity: 0.64, roughness: 0.26 },
      { scalar: 0.90, color: [0.87, 0.77, 0.69], opacity: 0.46, roughness: 0.24 },
      { scalar: 1.0, color: [0.89, 0.79, 0.71], opacity: 0.36, roughness: 0.22 },
    ],
  },
  {
    id: 'mr-brain-cortex',
    name: 'MRI Brain Cortex (Scalp-Free)',
    modality: 'MR',
    description: 'Band-pass cortical isolation across gray/white matter (0.24..0.66) that drops high-signal scalp fat (>0.78) to reveal gyri and sulci.',
    domainMin: 0.0,
    domainMax: 1.0,
    densityScale: 0.12,
    brdfWeight: 0.74,
    anisotropyG: 0.24,
    windowCenter: 0.45,
    windowWidth: 0.78,
    points: [
      { scalar: 0.0, color: [0.0, 0.0, 0.0], opacity: 0.0, roughness: 0.85 },
      { scalar: 0.19, color: [0.28, 0.22, 0.26], opacity: 0.0, roughness: 0.68 },
      { scalar: 0.24, color: [0.68, 0.52, 0.54], opacity: 0.16, roughness: 0.46 },
      { scalar: 0.38, color: [0.85, 0.72, 0.68], opacity: 0.54, roughness: 0.34 },
      { scalar: 0.54, color: [0.94, 0.87, 0.81], opacity: 0.78, roughness: 0.26 },
      { scalar: 0.66, color: [0.96, 0.91, 0.85], opacity: 0.68, roughness: 0.24 },
      { scalar: 0.74, color: [0.88, 0.78, 0.72], opacity: 0.20, roughness: 0.30 },
      { scalar: 0.78, color: [0.82, 0.70, 0.64], opacity: 0.04, roughness: 0.35 },
      { scalar: 1.0, color: [0.84, 0.72, 0.66], opacity: 0.03, roughness: 0.35 },
    ],
  },
  {
    id: 'mr-white-matter',
    name: 'MRI White Matter & Lesions',
    modality: 'MR',
    description: 'Isolates deep white matter tracts, brainstem, and hyperintense contrast-enhancing lesions (0.44..1.0).',
    domainMin: 0.0,
    domainMax: 1.0,
    densityScale: 0.135,
    brdfWeight: 0.78,
    anisotropyG: 0.22,
    windowCenter: 0.54,
    windowWidth: 0.74,
    points: [
      { scalar: 0.0, color: [0.0, 0.0, 0.0], opacity: 0.0, roughness: 0.85 },
      { scalar: 0.40, color: [0.30, 0.28, 0.34], opacity: 0.0, roughness: 0.62 },
      { scalar: 0.44, color: [0.74, 0.72, 0.78], opacity: 0.18, roughness: 0.40 },
      { scalar: 0.60, color: [0.92, 0.90, 0.86], opacity: 0.64, roughness: 0.26 },
      { scalar: 0.78, color: [0.97, 0.94, 0.88], opacity: 0.86, roughness: 0.20 },
      { scalar: 0.90, color: [0.98, 0.46, 0.34], opacity: 0.95, roughness: 0.18 },
      { scalar: 1.0, color: [1.0, 0.76, 0.56], opacity: 1.0, roughness: 0.14 },
    ],
  },
  {
    id: 'mr-angio-vessels',
    name: 'MRA Cerebral Vessels',
    modality: 'MR',
    description: 'High-threshold vascular isolation for MR angiography of carotid arteries and Circle of Willis.',
    domainMin: 0.0,
    domainMax: 1.0,
    densityScale: 0.16,
    brdfWeight: 0.80,
    anisotropyG: 0.22,
    windowCenter: 0.56,
    windowWidth: 0.72,
    points: [
      { scalar: 0.0, color: [0.0, 0.0, 0.0], opacity: 0.0, roughness: 0.8 },
      { scalar: 0.52, color: [0.32, 0.24, 0.30], opacity: 0.0, roughness: 0.6 },
      { scalar: 0.62, color: [0.76, 0.16, 0.18], opacity: 0.22, roughness: 0.30 },
      { scalar: 0.78, color: [0.96, 0.36, 0.22], opacity: 0.72, roughness: 0.22 },
      { scalar: 1.0, color: [1.0, 0.92, 0.78], opacity: 1.0, roughness: 0.14 },
    ],
  },
];

/**
 * Compute robust [low, high] scalar percentiles for non-CT (e.g. MR) volumes
 * so outlier bright voxels never compress brain parenchyma into the bottom of the LUT.
 */
export function computeRobustScalarRange(
  scalars: Float32Array | Int16Array | Uint8Array,
  fallbackMin: number,
  fallbackMax: number,
): [number, number] {
  const n = scalars.length;
  if (n === 0) return [fallbackMin, Math.max(fallbackMax, fallbackMin + 1)];
  const stride = Math.max(1, Math.floor(n / 60000));
  const sample: number[] = [];
  for (let i = 0; i < n; i += stride) {
    const v = scalars[i];
    if (Number.isFinite(v)) sample.push(v);
  }
  if (sample.length < 16) return [fallbackMin, Math.max(fallbackMax, fallbackMin + 1)];
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.01)];
  const hi = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.992))];
  return [lo, Math.max(hi, lo + 1)];
}

export function adaptPresetToVolume(
  preset: TransferFunctionPreset,
  modality: string,
  robustMin: number,
  robustMax: number,
): TransferFunctionPreset {
  if (modality === 'CT' && preset.modality === 'CT') {
    return preset;
  }
  const srcSpan = Math.max(1e-5, preset.domainMax - preset.domainMin);
  const dstMin = robustMin;
  const dstMax = Math.max(robustMax, dstMin + 1);
  return {
    ...preset,
    domainMin: dstMin,
    domainMax: dstMax,
    points: preset.points.map((p) => ({
      ...p,
      scalar: dstMin + ((p.scalar - preset.domainMin) / srcSpan) * (dstMax - dstMin),
    })),
  };
}

/**
 * Resolve final volume-adapted TransferFunctionPreset applying optional user-edited control points,
 * threshold domain shift ([-0.45..+0.45]), and opacity contrast gain ([0.25..2.5]).
 */
export function resolveEffectivePreset(
  preset: TransferFunctionPreset,
  modality: string,
  robustMin: number,
  robustMax: number,
  customPoints?: TransferFunctionControlPoint[] | null,
  thresholdShift = 0,
  opacityGain = 1,
): TransferFunctionPreset {
  const adapted = adaptPresetToVolume(preset, modality, robustMin, robustMax);
  const basePoints =
    customPoints && customPoints.length > 0 ? customPoints : adapted.points;

  const domainMin = adapted.domainMin;
  const domainMax = adapted.domainMax;
  const span = Math.max(1e-5, domainMax - domainMin);
  const shiftDelta = thresholdShift * span;
  const clampedGain = Math.max(0.0, opacityGain);

  const resolvedPoints: TransferFunctionControlPoint[] = basePoints.map((p) => ({
    scalar: Math.min(domainMax, Math.max(domainMin, p.scalar + shiftDelta)),
    color: [p.color[0], p.color[1], p.color[2]],
    opacity: Math.min(1, Math.max(0, p.opacity * clampedGain)),
    roughness: p.roughness,
  }));

  return {
    ...adapted,
    points: resolvedPoints,
  };
}

export function getPresetById(id: string): TransferFunctionPreset {
  return CLINICAL_TF_PRESETS.find((p) => p.id === id) ?? CLINICAL_TF_PRESETS[0];
}

/**
 * Rasterize a TransferFunctionPreset into a 256-entry RGBA32F/RGBA8 LUT:
 * - rgb: linear albedo color
 * - a: opacity / extinction density [0..1]
 * Also outputs a parallel 256-entry roughness array.
 */
export function bakeTransferFunctionLUT(
  preset: TransferFunctionPreset,
  resolution = 256,
): {
  rgbaFloat: Float32Array;
  rgba8: Uint8Array;
  roughness: Float32Array;
  prefixSum: Float32Array;
} {
  const rgbaFloat = new Float32Array(resolution * 4);
  const rgba8 = new Uint8Array(resolution * 4);
  const roughness = new Float32Array(resolution);
  const prefixSum = new Float32Array(resolution * 4);
  const pts = [...preset.points].sort((a, b) => a.scalar - b.scalar);
  const span = Math.max(1e-5, preset.domainMax - preset.domainMin);

  for (let i = 0; i < resolution; i++) {
    const t = i / (resolution - 1);
    const s = preset.domainMin + t * span;

    let col: Vec3 = pts[0].color;
    let op = pts[0].opacity;
    let rough = pts[0].roughness ?? 0.4;

    if (s <= pts[0].scalar) {
      col = pts[0].color;
      op = pts[0].opacity;
      rough = pts[0].roughness ?? 0.4;
    } else if (s >= pts[pts.length - 1].scalar) {
      const last = pts[pts.length - 1];
      col = last.color;
      op = last.opacity;
      rough = last.roughness ?? 0.4;
    } else {
      for (let k = 0; k < pts.length - 1; k++) {
        const a = pts[k];
        const b = pts[k + 1];
        if (s >= a.scalar && s <= b.scalar) {
          const u = (s - a.scalar) / Math.max(1e-5, b.scalar - a.scalar);
          col = [
            a.color[0] + (b.color[0] - a.color[0]) * u,
            a.color[1] + (b.color[1] - a.color[1]) * u,
            a.color[2] + (b.color[2] - a.color[2]) * u,
          ];
          op = a.opacity + (b.opacity - a.opacity) * u;
          rough = (a.roughness ?? 0.4) + ((b.roughness ?? 0.4) - (a.roughness ?? 0.4)) * u;
          break;
        }
      }
    }

    rgbaFloat[i * 4 + 0] = col[0];
    rgbaFloat[i * 4 + 1] = col[1];
    rgbaFloat[i * 4 + 2] = col[2];
    rgbaFloat[i * 4 + 3] = op;

    rgba8[i * 4 + 0] = Math.round(Math.min(1, Math.max(0, col[0])) * 255);
    rgba8[i * 4 + 1] = Math.round(Math.min(1, Math.max(0, col[1])) * 255);
    rgba8[i * 4 + 2] = Math.round(Math.min(1, Math.max(0, col[2])) * 255);
    rgba8[i * 4 + 3] = Math.round(Math.min(1, Math.max(0, op)) * 255);

    roughness[i] = rough;
  }

  // Exact 1D Trapezoidal Prefix-Sum Integral for Engel/Lum/Ma Pre-Integrated DVR Classification
  // prefixSum[i] = integral_{0..t_i} (alpha(u)*color(u), alpha(u)) du
  const dt = 1.0 / Math.max(1, resolution - 1);
  prefixSum[0] = 0;
  prefixSum[1] = 0;
  prefixSum[2] = 0;
  prefixSum[3] = 0;
  for (let i = 1; i < resolution; i++) {
    const p0 = (i - 1) * 4;
    const p1 = i * 4;
    const a0 = rgbaFloat[p0 + 3];
    const a1 = rgbaFloat[p1 + 3];
    prefixSum[p1 + 0] = prefixSum[p0 + 0] + 0.5 * (rgbaFloat[p0 + 0] * a0 + rgbaFloat[p1 + 0] * a1) * dt;
    prefixSum[p1 + 1] = prefixSum[p0 + 1] + 0.5 * (rgbaFloat[p0 + 1] * a0 + rgbaFloat[p1 + 1] * a1) * dt;
    prefixSum[p1 + 2] = prefixSum[p0 + 2] + 0.5 * (rgbaFloat[p0 + 2] * a0 + rgbaFloat[p1 + 2] * a1) * dt;
    prefixSum[p1 + 3] = prefixSum[p0 + 3] + 0.5 * (a0 + a1) * dt;
  }

  return { rgbaFloat, rgba8, roughness, prefixSum };
}

/** Perceptually uniform Inferno/Hot-Metal colormap LUT (256 RGBA8) for PET SUV emission */
export function bakePetColormapLUT(resolution = 256): Uint8Array {
  const stops: Array<[number, Vec3, number]> = [
    [0.0, [0.0, 0.0, 0.0], 0.0],
    [0.12, [0.16, 0.04, 0.30], 0.12],
    [0.32, [0.55, 0.10, 0.42], 0.35],
    [0.55, [0.88, 0.28, 0.18], 0.65],
    [0.78, [0.99, 0.64, 0.12], 0.88],
    [1.0, [1.0, 0.98, 0.78], 1.0],
  ];
  const lut = new Uint8Array(resolution * 4);
  for (let i = 0; i < resolution; i++) {
    const t = i / (resolution - 1);
    let c: Vec3 = stops[0][1];
    let a = stops[0][2];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        const u = (t - stops[k][0]) / (stops[k + 1][0] - stops[k][0]);
        c = [
          stops[k][1][0] + (stops[k + 1][1][0] - stops[k][1][0]) * u,
          stops[k][1][1] + (stops[k + 1][1][1] - stops[k][1][1]) * u,
          stops[k][1][2] + (stops[k + 1][1][2] - stops[k][1][2]) * u,
        ];
        a = stops[k][2] + (stops[k + 1][2] - stops[k][2]) * u;
        break;
      }
    }
    lut[i * 4 + 0] = Math.round(c[0] * 255);
    lut[i * 4 + 1] = Math.round(c[1] * 255);
    lut[i * 4 + 2] = Math.round(c[2] * 255);
    lut[i * 4 + 3] = Math.round(a * 255);
  }
  return lut;
}
