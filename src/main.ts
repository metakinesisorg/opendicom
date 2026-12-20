import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-500.css';
import '@fontsource/inter/latin-600.css';
import '@fontsource/ibm-plex-mono/latin-400.css';
import '@fontsource/ibm-plex-mono/latin-500.css';

import { getShowcasePathologyReport } from './ai/pathologyParser';
import { compileSemanticQuery, type SegSourceKind } from './ai/semanticCompiler';
import type { VlmScoutConfig } from './ai/vlmSliceScout';
import {
  BRAIN_SMART_PRESETS,
  CT_SMART_PRESETS,
  TOTALSEG_SMART_PRESETS,
  type SmartAnatomyPreset,
} from './ai/smartPresets';
import {
  APP_CONFIG,
  DICOMWEB_SHOWCASES,
  LOCAL_ZIP_SHOWCASES,
  resolveSampleUrl,
} from './config';
import {
  buildShareUrl,
  parseShareStateFromLocation,
  type ShareViewState,
} from './core/shareState';
import {
  CLINICAL_TF_PRESETS,
  computeRobustScalarRange,
  getPresetById,
} from './core/transferFunctions';
import type {
  CutawayMode,
  FrameTelemetry,
  GeometryBoostParams,
  RenderParams,
  StudyCollection,
  Vec3,
  Vec4,
  VolumeData,
} from './core/types';
import { BrickAtlasGPU } from './gpu/brickAtlas';
import { initWebGPU, type WebGPUContext } from './gpu/webgpuContext';
import type { IngestProgress } from './ingest/dicomParser';
import { recomputePetVolumeSuv } from './ingest/petSuv';
import { MprRenderer } from './render/mprRenderer';
import { PathTraceRenderer, type CameraViewPreset } from './render/pathTraceRenderer';
import {
  AppShell,
  type AutoAnatomyMode,
  type LayoutMode,
  type ShowcaseOption,
} from './ui/appShell';

const DEFAULT_SHOWCASE_ID = 'upenn-gbm';

const SHOWCASE_OPTIONS: ShowcaseOption[] = [
  ...LOCAL_ZIP_SHOWCASES.map((s) => ({
    id: s.id,
    title: s.title,
    subtitle: s.subtitle,
    badge: s.badge,
  })),
  ...DICOMWEB_SHOWCASES.map((s) => ({
    id: s.id,
    title: `${s.label} (Live NCI IDC / WADO)`,
    subtitle: s.description,
    badge: s.modalities.join('+'),
  })),
  {
    id: 'phantom',
    title: 'Thoracic Oncology PET-CT + SEG',
    subtitle: '192x192x160 CT + FDG PET (SUVmax 11.8) + 4 lesions (Instant)',
    badge: 'PET-CT + SEG',
  },
];

function createDefaultParams(): RenderParams {
  const preset = CLINICAL_TF_PRESETS[0];
  return {
    renderMode: 'pathtrace',
    presetId: preset.id,
    densityScale: preset.densityScale,
    exposure: 1.08,
    brdfWeight: preset.brdfWeight,
    anisotropyG: preset.anisotropyG,
    lightAzimuthDeg: 38,
    lightElevationDeg: 28,
    ambientIntensity: 0.42,
    keyLightIntensity: 1.65,
    denoiserEnabled: true,
    petEnabled: true,
    petOpacity: 0.82,
    petSuvMin: 2.0,
    petSuvMax: 12.0,
    segEnabled: true,
    segOpacity: 0.45,
    segMaskMode: 'overlay',
    segOrganOpacity: {},
    clipBox: { min: [0, 0, 0], max: [1, 1, 1] },
    cutawayMode: 'none',
    cutPlaneShading: true,
    tfThresholdShift: 0,
    tfOpacityGain: 1.0,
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
    mprWindowCenter: preset.windowCenter,
    mprWindowWidth: preset.windowWidth,
    mprCrosshairUvw: [0.5, 0.5, 0.5],
    mprSlabMm: 0,
    mprBlendMode: 'slice',
  };
}

function progressToPct(p: IngestProgress): number | undefined {
  if (p.total > 0) {
    return Math.min(100, Math.max(0, Math.round((p.processed / p.total) * 100)));
  }
  return undefined;
}

function progressToMessage(p: IngestProgress): string {
  if (p.total > 0) {
    return `${p.phase} (${p.processed}/${p.total})`;
  }
  return p.processed > 0 ? `${p.phase} (${p.processed})` : p.phase;
}

async function bootstrap(): Promise<void> {
  const root = document.getElementById('app');
  if (!root) {
    throw new Error('Missing #app root container');
  }

  let params = createDefaultParams();
  let studies: StudyCollection[] = [];
  let activeCt: VolumeData | null = null;
  let activePet: VolumeData | null = null;
  let activeSeg: VolumeData | null = null;

  let gpuCtx: WebGPUContext | null = null;
  let atlas: BrickAtlasGPU | null = null;
  let ptRenderer: PathTraceRenderer | null = null;
  let mprRenderer: MprRenderer | null = null;
  let hoveredUvw: Vec3 | null = null;
  let lastTelemetry: FrameTelemetry | null = null;
  let currentLayout: LayoutMode = 'quad';
  let mprDirty = true;
  let activeSmartPresetId: string | null = null;
  let autoAnatomyRunning = false;
  let activeSegSource: SegSourceKind = 'none';
  let activeShowcaseId: string | null = DEFAULT_SHOWCASE_ID;
  let lastSemanticQuery = '';
  let pathologyRunning = false;
  let lastPathologyCentroidUvw: Vec3 | null = null;
  const expertSegByStudyUid = new Map<string, VolumeData>();
  const aiSegMetaById = new Map<
    string,
    {
      summary: string;
      presets: SmartAnatomyPreset[];
      activePresetId: string | null;
      segSource: SegSourceKind;
    }
  >();

  const handleWandSample = (uvw: Vec3, isNegative: boolean): void => {
    if (!atlas) return;
    if (atlas.ensureHessianComputed()) {
      ptRenderer?.refreshAtlasBindings();
    }
    const { featA, featB } = atlas.sampleFeatureAtUvw(uvw);
    params = {
      ...params,
      wand: isNegative
        ? {
            ...params.wand,
            enabled: true,
            hasNegative: true,
            negativeFeatA: featA,
            negativeFeatB: featB,
            negativeUvw: [...uvw] as Vec3,
          }
        : {
            ...params.wand,
            enabled: true,
            hasPositive: true,
            positiveFeatA: featA,
            positiveFeatB: featB,
            positiveUvw: [...uvw] as Vec3,
          },
    };
    ptRenderer?.updateParams(params);
    mprRenderer?.setParams(params);
    shell.updateParams(params);
    mprDirty = true;
  };

  const handleClearWand = (): void => {
    params = {
      ...params,
      wand: {
        ...params.wand,
        enabled: false,
        hasPositive: false,
        hasNegative: false,
        positiveFeatA: [0.5, 0.5, 0.5, 0.5],
        positiveFeatB: [0.5, 0.5, 0.5, 0.5],
        negativeFeatA: [0.5, 0.5, 0.5, 0.5],
        negativeFeatB: [0.5, 0.5, 0.5, 0.5],
        positiveUvw: null,
        negativeUvw: null,
      },
    };
    ptRenderer?.updateParams(params);
    mprRenderer?.setParams(params);
    shell.updateParams(params);
    mprDirty = true;
  };

  const sampleZipUrl = (fileName: string): string => resolveSampleUrl(fileName);

  const activateStudyVolumes = (
    study: StudyCollection,
    preferredVolumeId?: string,
    preferredPresetId?: string,
    preferredCutaway?: CutawayMode,
  ): void => {
    if (!gpuCtx) return;

    const ctVol =
      (preferredVolumeId
        ? study.volumes.find((v) => v.id === preferredVolumeId)
        : undefined) ??
      study.volumes.find((v) => v.modality === 'CT') ??
      study.volumes.find((v) => v.modality === 'MR') ??
      study.volumes[0] ??
      null;

    if (!ctVol) {
      shell.setError('No renderable 3D volume found in the loaded study.');
      return;
    }

    const petVol = study.volumes.find((v) => v.modality === 'PT' && v.id !== ctVol.id) ?? null;
    const segVol = study.volumes.find((v) => v.modality === 'SEG' && v.id !== ctVol.id) ?? null;

    activeCt = ctVol;
    activePet = petVol;
    activeSeg = segVol;

    const nextPresetId =
      preferredPresetId ??
      (ctVol.modality === 'MR' ? 'mr-whole-head' : params.presetId);
    const preset = getPresetById(nextPresetId);

    const isMr = ctVol.modality === 'MR';
    const [mrMin, mrMax] = isMr
      ? computeRobustScalarRange(ctVol.scalars, ctVol.scalarMin, ctVol.scalarMax)
      : [0, 1];
    const mrSpan = Math.max(1, mrMax - mrMin);

    const existingAiMeta = segVol ? aiSegMetaById.get(segVol.id) ?? null : null;
    if (segVol && !existingAiMeta && !segVol.id.startsWith('pathology-tumor:')) {
      expertSegByStudyUid.set(study.studyInstanceUID, segVol);
    }
    const storedExpertSeg = expertSegByStudyUid.get(study.studyInstanceUID) ?? null;
    lastPathologyCentroidUvw = null;

    const showcasePath = getShowcasePathologyReport(activeShowcaseId);
    if (showcasePath) {
      shell.setCaseMetadata(showcasePath.verifiedMetadata, showcasePath.sourceCitation);
      shell.setPathologyReport(showcasePath.reportText, showcasePath.sourceCitation);
    } else {
      shell.setCaseMetadata([], '');
      if (!shell.getPathologyReportText().trim()) {
        shell.setPathologyReport('', 'Custom Note');
      }
    }
    shell.setSeedMode(false);
    mprRenderer?.setSeedMode(false);
    shell.setPathologyState({
      running: false,
      summary: null,
      hasCentroid: false,
      hasExpertSeg: storedExpertSeg !== null,
      showingExpertSeg: storedExpertSeg !== null && segVol?.id === storedExpertSeg.id,
    });
    activeSmartPresetId = existingAiMeta ? existingAiMeta.activePresetId : null;
    activeSegSource = existingAiMeta
      ? existingAiMeta.segSource
      : segVol
        ? 'preloaded'
        : 'none';

    const hasClinicalTumorSeg =
      !existingAiMeta &&
      Boolean(
        segVol?.segmentLabels?.some((s) =>
          /(gtv|ctv|ptv|tumor|tumour|neoplasm|lesion|metasta|cancer)/i.test(s.name),
        ),
      );
    const clinicalSegOrganOpacity: Record<number, number> = {};
    if (hasClinicalTumorSeg && segVol?.segmentLabels) {
      for (const s of segVol.segmentLabels) {
        const isTumor = /(gtv|ctv|ptv|tumor|tumour|neoplasm|lesion|metasta|cancer)/i.test(s.name);
        clinicalSegOrganOpacity[s.id] = isTumor ? 1.0 : 0.24;
      }
    }

    params = {
      ...params,
      presetId: preset.id,
      densityScale: preset.densityScale,
      brdfWeight: preset.brdfWeight,
      anisotropyG: preset.anisotropyG,
      petEnabled: petVol !== null,
      segEnabled: segVol !== null,
      segOpacity: segVol !== null && !existingAiMeta ? (hasClinicalTumorSeg ? 0.85 : 0.58) : params.segOpacity,
      segMaskMode: existingAiMeta ? params.segMaskMode : hasClinicalTumorSeg ? 'glass' : 'overlay',
      segOrganOpacity: existingAiMeta ? { ...params.segOrganOpacity } : clinicalSegOrganOpacity,
      cutawayMode: preferredCutaway ?? 'none',
      cutPlaneShading: true,
      tfThresholdShift: 0,
      tfOpacityGain: 1.0,
      customTfPoints: null,
      segVisibility: existingAiMeta ? { ...params.segVisibility } : {},
      softPosteriorsEnabled: false,
      softPosteriorWeights: [1, 1, 1, 1],
      geometryBoost: { vesselness: 0, sheetness: 0, blobness: 0, edgeGlass: 0 },
      wand: {
        ...params.wand,
        enabled: false,
        hasPositive: false,
        hasNegative: false,
        positiveUvw: null,
        negativeUvw: null,
      },
      mprWindowCenter:
        ctVol.modality === 'CT'
          ? preset.windowCenter
          : isMr && preset.modality === 'MR'
            ? mrMin + preset.windowCenter * mrSpan
            : ctVol.defaultWindowCenter,
      mprWindowWidth:
        ctVol.modality === 'CT'
          ? preset.windowWidth
          : isMr && preset.modality === 'MR'
            ? preset.windowWidth * mrSpan
            : ctVol.defaultWindowWidth,
      mprCrosshairUvw: [0.5, 0.5, 0.5],
      clipBox: { min: [0, 0, 0], max: [1, 1, 1] },
    };

    const prevAtlas = atlas;
    const nextAtlas = new BrickAtlasGPU(gpuCtx, ctVol, {
      petVolume: petVol,
      segVolume: segVol,
      initialPreset: preset,
      initialDensityScale: params.densityScale,
      initialPetMaxOpacity: params.petEnabled && petVol ? params.petOpacity : 0,
    });
    atlas = nextAtlas;

    if (!ptRenderer || !mprRenderer) {
      const canvases = shell.getCanvases();
      ptRenderer = new PathTraceRenderer(gpuCtx, canvases.volume3d, nextAtlas, params);
      mprRenderer = new MprRenderer(
        gpuCtx,
        {
          axial: canvases.axial,
          coronal: canvases.coronal,
          sagittal: canvases.sagittal,
        },
        nextAtlas,
        {
          onCrosshairChange: (uvw) => {
            params = { ...params, mprCrosshairUvw: uvw };
            ptRenderer?.updateParams(params);
            mprRenderer?.setParams(params);
            mprDirty = true;
          },
          onWindowLevelChange: (wc, ww) => {
            params = { ...params, mprWindowCenter: wc, mprWindowWidth: ww };
            ptRenderer?.updateParams(params);
            mprRenderer?.setParams(params);
            shell.updateParams(params);
            mprDirty = true;
          },
          onHoverProbe: (uvw) => {
            hoveredUvw = uvw;
          },
          onWandSample: (uvw, isNegative) => {
            handleWandSample(uvw, isNegative);
          },
          onSeedLesion: (uvw) => {
            void handleSeedLesionAtUvw(uvw);
          },
        },
      );
      mprRenderer.setParams(params);
      mprRenderer.resizeAll();
    } else {
      ptRenderer.setAtlas(nextAtlas, true);
      ptRenderer.updateParams(params);
      mprRenderer.setAtlas(nextAtlas);
      mprRenderer.setParams(params);
    }

    if (prevAtlas) {
      prevAtlas.destroy();
    }

    shell.updateStudies(studies, activeCt, activePet, activeSeg);
    shell.updateParams(params);
    shell.setSpectraStatus({ hasSoftPosteriors: false, featSource: nextAtlas.featSource });
    shell.setSemanticFeedback(null);
    if (existingAiMeta) {
      shell.setAutoAnatomyState({
        running: false,
        summary: existingAiMeta.summary,
        presets: existingAiMeta.presets,
        activePresetId: existingAiMeta.activePresetId,
      });
    } else {
      shell.setAutoAnatomyState({
        running: false,
        summary: null,
        presets: [],
        activePresetId: null,
      });
    }
    mprDirty = true;
  };

  const addAndActivateStudy = (
    study: StudyCollection,
    preferredPresetId?: string,
    preferredCutaway?: CutawayMode,
  ): void => {
    const existingIdx = studies.findIndex(
      (s) => s.studyInstanceUID === study.studyInstanceUID,
    );
    if (existingIdx >= 0) {
      studies[existingIdx] = study;
    } else {
      studies = [study, ...studies];
    }
    activateStudyVolumes(study, undefined, preferredPresetId, preferredCutaway);
  };

  const handleLoadShowcase = async (
    sourceId: string,
    opts?: { silentOnError?: boolean },
  ): Promise<boolean> => {
    shell.setError(null);
    lastSemanticQuery = '';
    try {
      if (sourceId === 'phantom') {
        shell.setLoading('Synthesizing thoracic oncology PET-CT phantom...', 35);
        await new Promise((r) => setTimeout(r, 10));
        const { generateThoracicOncologyPhantom } = await import('./ingest/syntheticPhantom');
        const phantom = generateThoracicOncologyPhantom();
        activeShowcaseId = 'phantom';
        addAndActivateStudy(phantom, 'ct-cinematic-thorax', 'none');
        shell.setLoading(null);
        return true;
      }

      const localZip = LOCAL_ZIP_SHOWCASES.find((s) => s.id === sourceId);
      if (localZip) {
        shell.setLoading(`Streaming ${localZip.title}...`, 5);
        const { loadDicomZipUrl } = await import('./ingest/dicomWebLoader');
        const study = await loadDicomZipUrl(sampleZipUrl(localZip.fileName), (p) => {
          shell.setLoading(progressToMessage(p), progressToPct(p));
        });
        activeShowcaseId = localZip.id;
        addAndActivateStudy(study, localZip.preset, localZip.cutaway);
        shell.setLoading(null);
        return true;
      }

      const dicomWebCase = DICOMWEB_SHOWCASES.find((s) => s.id === sourceId);
      if (dicomWebCase) {
        shell.setLoading(`Connecting to DICOMweb (${dicomWebCase.label})...`, 5);
        const { loadDicomWebStudy } = await import('./ingest/dicomWebLoader');
        const study = await loadDicomWebStudy(dicomWebCase.studyInstanceUID, {
          baseUrl: APP_CONFIG.defaultDicomWebUrl,
          onProgress: (p) => {
            shell.setLoading(progressToMessage(p), progressToPct(p));
          },
        });
        activeShowcaseId = dicomWebCase.id;
        addAndActivateStudy(study, 'ct-cinematic-thorax', 'none');
        shell.setLoading(null);
        return true;
      }
      return false;
    } catch (err) {
      shell.setLoading(null);
      if (!opts?.silentOnError) {
        const msg = err instanceof Error ? err.message : String(err);
        shell.setError(`Failed to load showcase "${sourceId}": ${msg}`);
      }
      return false;
    }
  };

  const attachAutoSegToActiveStudy = (segVolume: VolumeData): void => {
    const currentCt = activeCt;
    const ownerStudy = currentCt
      ? studies.find((s) => s.volumes.some((v) => v.id === currentCt.id))
      : undefined;
    if (ownerStudy) {
      ownerStudy.volumes = [
        ...ownerStudy.volumes.filter(
          (v) => !(v.modality === 'SEG' && aiSegMetaById.has(v.id)),
        ),
        segVolume,
      ];
    }
    activeSeg = segVolume;
    atlas?.setSegVolume(segVolume);
    ptRenderer?.refreshAtlasBindings();
    mprRenderer?.rebuildBindGroup();
    shell.updateStudies(studies, activeCt, activePet, activeSeg);
  };

  const handleApplySmartPreset = (preset: SmartAnatomyPreset): void => {
    activeSmartPresetId = preset.id;

    // Pair TotalSegmentator presets with smooth hardware-trilinear soft posteriors so
    // 3 mm CT organs render cleanly over real 1 mm CT density without voxel stair-stepping.
    const totalsegSoftWeights: Record<string, Vec4> = {
      'ts-all': [0.35, 1.0, 1.0, 0.65],
      'ts-brain-cord': [0.14, 0.0, 1.0, 0.0],
      'ts-vessels': [0.16, 1.0, 0.0, 0.0],
      'ts-skeleton': [1.0, 0.0, 0.0, 0.0],
      'ts-airway-lungs': [0.0, 0.0, 0.0, 1.0],
    };

    if (preset.id === 'ts-brain-cord' && activeCt?.modality === 'CT') {
      applyPresetToParams('ct-brain-parenchyma');
    }

    const tsSoft = totalsegSoftWeights[preset.id];
    const isBrainWhole = preset.id === 'brain-whole';
    const nextSoftEnabled = tsSoft
      ? true
      : isBrainWhole
        ? Boolean(atlas?.hasSoftPosteriors)
        : false;

    params = {
      ...params,
      segEnabled: true,
      segOpacity: 1.0,
      segMaskMode: preset.segMaskMode,
      segVisibility: { ...preset.visibility },
      segOrganOpacity: { ...preset.opacity },
      softPosteriorsEnabled: nextSoftEnabled,
      softPosteriorWeights: tsSoft
        ? [...tsSoft] as Vec4
        : isBrainWhole
          ? [1, 1, 1, 1]
          : params.softPosteriorWeights,
    };
    if (activeSeg) {
      const meta = aiSegMetaById.get(activeSeg.id);
      if (meta) {
        meta.activePresetId = preset.id;
      }
    }
    ptRenderer?.updateParams(params);
    mprRenderer?.setParams(params);
    shell.updateParams(params);
    shell.setAutoAnatomyState({ running: false, activePresetId: activeSmartPresetId });
    mprDirty = true;
  };

  const handleRunAutoAnatomy = async (requestedMode?: AutoAnatomyMode): Promise<void> => {
    if (autoAnatomyRunning || !gpuCtx || !activeCt || !atlas) return;

    const mode: AutoAnatomyMode =
      requestedMode ?? (activeCt.modality === 'MR' ? 'brain' : 'ct-fast');

    autoAnatomyRunning = true;
    shell.setError(null);
    shell.setAutoAnatomyState({
      running: true,
      mode,
      message: 'Starting AI segmentation...',
      pct: 1,
    });
    shell.setLoading('Starting AI segmentation...', 1);

    try {
      if (mode === 'brain') {
        const { segmentBrainMeshNet } = await import('./ai/meshnetBrainSeg');
        const result = await segmentBrainMeshNet(gpuCtx, activeCt, (msg, pct) => {
          shell.setAutoAnatomyState({ running: true, mode, message: msg, pct });
          shell.setLoading(msg, pct);
        });

        const detectedCount = Object.entries(result.stats.classCounts).filter(
          ([k, count]) => Number(k) > 0 && count > 0,
        ).length;
        const summary = `${detectedCount} brain structures · ${Math.round(result.stats.brainMl).toLocaleString()} mL · ${(result.stats.elapsedMs / 1000).toFixed(1)}s`;

        aiSegMetaById.set(result.segVolume.id, {
          summary,
          presets: BRAIN_SMART_PRESETS,
          activePresetId: BRAIN_SMART_PRESETS[0].id,
          segSource: 'meshnet18',
        });

        attachAutoSegToActiveStudy(result.segVolume);
        atlas.setSoftPosteriors(result.softPosteriors, result.softDims);
        atlas.setLearnedEmbeddingFeatures(result.embedA, result.embedB, result.embedDims);
        ptRenderer?.refreshAtlasBindings();
        mprRenderer?.rebuildBindGroup();

        activeSegSource = 'meshnet18';
        params = {
          ...params,
          cutawayMode: 'none',
          softPosteriorsEnabled: true,
          softPosteriorWeights: [1, 1, 1, 1],
        };
        handleApplySmartPreset(BRAIN_SMART_PRESETS[0]);
        shell.setSpectraStatus({ hasSoftPosteriors: true, featSource: 'meshnet-neural' });
        shell.setAutoAnatomyState({
          running: false,
          summary,
          presets: BRAIN_SMART_PRESETS,
          activePresetId: BRAIN_SMART_PRESETS[0].id,
        });
      } else if (mode === 'ct-fast') {
        const { segmentCtSmartAnatomy } = await import('./ai/ctAnatomySeg');
        const result = await segmentCtSmartAnatomy(activeCt, (msg, pct) => {
          shell.setAutoAnatomyState({ running: true, mode, message: msg, pct });
          shell.setLoading(msg, pct);
        });

        const summary =
          result.stats.tableVoxelsRemoved > 0
            ? `7 CT compartments · Table stripped · ${(result.stats.elapsedMs / 1000).toFixed(1)}s`
            : `7 CT compartments · ${(result.stats.elapsedMs / 1000).toFixed(1)}s`;

        aiSegMetaById.set(result.segVolume.id, {
          summary,
          presets: CT_SMART_PRESETS,
          activePresetId: CT_SMART_PRESETS[0].id,
          segSource: 'ct-fast',
        });

        attachAutoSegToActiveStudy(result.segVolume);
        atlas.setSoftPosteriors(result.softPosteriors, result.softDims);
        ptRenderer?.refreshAtlasBindings();
        mprRenderer?.rebuildBindGroup();

        activeSegSource = 'ct-fast';
        handleApplySmartPreset(CT_SMART_PRESETS[0]);
        shell.setSpectraStatus({ hasSoftPosteriors: true, featSource: atlas.featSource });
        shell.setAutoAnatomyState({
          running: false,
          summary,
          presets: CT_SMART_PRESETS,
          activePresetId: CT_SMART_PRESETS[0].id,
        });
      } else if (mode === 'ct-deep') {
        const { segmentCtTotalSegmentator } = await import('./ai/totalSegCt');
        const result = await segmentCtTotalSegmentator(activeCt, (msg, pct) => {
          shell.setAutoAnatomyState({ running: true, mode, message: msg, pct });
          shell.setLoading(msg, pct);
        });

        const summary = `${result.stats.organsDetected} CT organs · TotalSeg 3mm · ${(result.stats.elapsedMs / 1000).toFixed(1)}s`;

        aiSegMetaById.set(result.segVolume.id, {
          summary,
          presets: TOTALSEG_SMART_PRESETS,
          activePresetId: TOTALSEG_SMART_PRESETS[0].id,
          segSource: 'totalseg',
        });

        attachAutoSegToActiveStudy(result.segVolume);
        atlas.setSoftPosteriors(result.softPosteriors, result.softDims);
        ptRenderer?.refreshAtlasBindings();
        mprRenderer?.rebuildBindGroup();

        activeSegSource = 'totalseg';
        params = {
          ...params,
          cutawayMode: 'none',
          softPosteriorsEnabled: true,
          softPosteriorWeights: [0.35, 1.0, 1.0, 0.65],
        };
        handleApplySmartPreset(TOTALSEG_SMART_PRESETS[0]);
        shell.setSpectraStatus({ hasSoftPosteriors: true, featSource: atlas.featSource });
        shell.setAutoAnatomyState({
          running: false,
          summary,
          presets: TOTALSEG_SMART_PRESETS,
          activePresetId: TOTALSEG_SMART_PRESETS[0].id,
        });
      } else {
        shell.setError(
          `Auto-Identify Anatomy is supported for MR and CT volumes (active: ${activeCt.modality}).`,
        );
        shell.setAutoAnatomyState({ running: false });
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      shell.setError(`Auto-Identify Anatomy failed: ${msg}`);
      shell.setAutoAnatomyState({ running: false });
    } finally {
      autoAnatomyRunning = false;
      shell.setLoading(null);
    }
  };

  const applyPresetToParams = (presetId: string): void => {
    const preset = getPresetById(presetId);
    let wc = preset.windowCenter;
    let ww = preset.windowWidth;
    if (activeCt && activeCt.modality !== 'CT') {
      const [rMin, rMax] = computeRobustScalarRange(
        activeCt.scalars,
        activeCt.scalarMin,
        activeCt.scalarMax,
      );
      const span = Math.max(1, rMax - rMin);
      if (preset.modality === 'MR') {
        wc = rMin + preset.windowCenter * span;
        ww = preset.windowWidth * span;
      } else {
        wc = activeCt.defaultWindowCenter;
        ww = activeCt.defaultWindowWidth;
      }
    }
    params = {
      ...params,
      presetId: preset.id,
      densityScale: preset.densityScale,
      brdfWeight: preset.brdfWeight,
      anisotropyG: preset.anisotropyG,
      tfThresholdShift: 0,
      tfOpacityGain: 1.0,
      customTfPoints: null,
      mprWindowCenter: wc,
      mprWindowWidth: ww,
    };
  };

  let seedWithSamNext = false;
  let vlmScoutRunning = false;
  let deferredInstallPrompt: { prompt: () => Promise<void>; userChoice: Promise<{ outcome: string }> } | null = null;

  if (typeof window !== 'undefined') {
    window.addEventListener('beforeinstallprompt', (ev) => {
      ev.preventDefault();
      deferredInstallPrompt = ev as unknown as typeof deferredInstallPrompt;
    });
    if ('serviceWorker' in navigator && (window.location.protocol === 'https:' || window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost')) {
      window.addEventListener('load', () => {
        void navigator.serviceWorker.register('./sw.js').catch(() => undefined);
      });
    }
  }

  const handleSeedLesionAtUvw = async (seedUvw: Vec3, forceSam?: boolean, maxRadiusMm?: number): Promise<void> => {
    if (!activeCt || !atlas) return;
    const useSam = forceSam ?? seedWithSamNext;
    seedWithSamNext = false;
    shell.setSeedMode(false);
    mprRenderer?.setSeedMode(false);
    shell.setError(null);
    shell.setLoading(
      useSam
        ? 'Running local SlimSAM-77 ONNX lesion segmentation...'
        : 'Isolating seeded 3D lesion & measuring axial RECIST 1.1...',
      useSam ? 12 : 30,
    );

    try {
      let result: import('./ai/seedLesionSeg').SeedLesionResult;
      if (useSam) {
        const { segmentLesionWithSlimSam } = await import('./ai/samLesionSeg');
        result = await segmentLesionWithSlimSam({
          primaryVolume: activeCt,
          petVolume: activePet,
          seedUvw,
          windowCenter: params.mprWindowCenter,
          windowWidth: params.mprWindowWidth,
          onProgress: (msg, pct) => shell.setLoading(msg, pct),
        });
      } else {
        const { segmentLesionFromSeed } = await import('./ai/seedLesionSeg');
        result = segmentLesionFromSeed({
          primaryVolume: activeCt,
          petVolume: activePet,
          seedUvw,
          maxRadiusMm,
        });
      }

      const ownerStudy = studies.find((s) => s.volumes.some((v) => v.id === activeCt?.id));
      const expertSeg = ownerStudy
        ? expertSegByStudyUid.get(ownerStudy.studyInstanceUID) ?? null
        : null;

      if (ownerStudy) {
        ownerStudy.volumes = [
          ...ownerStudy.volumes.filter(
            (v) => !v.id.startsWith('seeded-lesion:') && !v.id.startsWith('slimsam-lesion:'),
          ),
          result.segVolume,
        ];
      }
      activeSeg = result.segVolume;
      activeSegSource = 'preloaded';
      lastPathologyCentroidUvw = [...result.centroidUvw] as Vec3;

      atlas.setSegVolume(result.segVolume);
      ptRenderer?.refreshAtlasBindings();
      mprRenderer?.rebuildBindGroup();

      if (activeCt.modality === 'MR') {
        applyPresetToParams('mr-brain-cortex');
      } else if (activeCt.modality === 'CT') {
        applyPresetToParams('ct-soft-tissue-mauve');
      }

      params = {
        ...params,
        segEnabled: true,
        segOpacity: 0.92,
        segMaskMode: 'glass',
        segVisibility: { 1: true },
        segOrganOpacity: { 1: 0.95 },
        softPosteriorsEnabled: false,
        cutawayMode: 'none',
        petEnabled: activePet !== null,
        mprCrosshairUvw: [...result.centroidUvw] as Vec3,
      };

      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateStudies(studies, activeCt, activePet, activeSeg);
      shell.updateParams(params);
      shell.setPathologyState({
        running: false,
        summary: result.summary,
        hasCentroid: result.volumeMl > 0,
        hasExpertSeg: expertSeg !== null,
        showingExpertSeg: false,
      });
      shell.showToast(result.summary, 3200);
      mprDirty = true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      shell.setError(`${useSam ? 'SlimSAM' : 'Seeded'} lesion isolation failed: ${msg}`);
    } finally {
      shell.setLoading(null);
    }
  };

  const handleRunVlmScout = async (config: VlmScoutConfig): Promise<void> => {
    if (vlmScoutRunning || !activeCt) return;
    vlmScoutRunning = true;
    shell.setError(null);
    shell.setVlmScoutState({ running: true, status: 'Rendering 16-slice anonymized contact sheet...' });

    try {
      const { runVlmSliceScout } = await import('./ai/vlmSliceScout');
      const scout = await runVlmSliceScout({
        volume: activeCt,
        windowCenter: params.mprWindowCenter,
        windowWidth: params.mprWindowWidth,
        config,
      });

      if (!scout.prediction.found) {
        const msg = `No focal lesion reported: ${scout.prediction.finding}`;
        shell.setVlmScoutState({ running: false, status: msg });
        shell.showToast(msg, 3200);
        return;
      }

      const statusText = `${scout.prediction.finding} · Axial ${scout.sliceIndex}/${scout.sliceCount}`;
      shell.setVlmScoutState({ running: false, status: statusText });
      await handleSeedLesionAtUvw(scout.seedUvw, false, Math.max(25, scout.prediction.radiusMm * 1.4));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      shell.setVlmScoutState({ running: false, status: msg });
      shell.setError(msg);
    } finally {
      vlmScoutRunning = false;
    }
  };

  const handleRunPathologyIsolation = async (rawReport?: string): Promise<void> => {
    if (pathologyRunning || !activeCt || !atlas) return;
    const reportText = (rawReport ?? shell.getPathologyReportText()).trim();
    if (!reportText) {
      shell.setError('Enter or paste a pathology / radiology report first to isolate the tumor.');
      return;
    }

    pathologyRunning = true;
    shell.setError(null);
    shell.setPathologyState({ running: true });
    shell.setLoading('Running pathology-guided 3D tumor isolation...', 20);

    try {
      const { isolateTumorFromPathology } = await import('./ai/pathologyTumorSeg');
      const ownerStudy = studies.find((s) => s.volumes.some((v) => v.id === activeCt?.id));
      const expertSeg = ownerStudy
        ? expertSegByStudyUid.get(ownerStudy.studyInstanceUID) ?? null
        : null;

      const result = await isolateTumorFromPathology({
        primaryVolume: activeCt,
        petVolume: activePet,
        existingAnatomySeg: activeSegSource === 'meshnet18' ? activeSeg : null,
        expertSeg,
        reportText,
        onProgress: (msg, pct) => shell.setLoading(msg, pct),
      });

      const segOrganOpacity: Record<number, number> = {};
      const segVisibility: Record<number, boolean> = {};
      for (const s of result.segVolume.segmentLabels ?? []) {
        segOrganOpacity[s.id] = s.opacity;
        segVisibility[s.id] = s.visible;
      }

      if (ownerStudy) {
        ownerStudy.volumes = [
          ...ownerStudy.volumes.filter((v) => !v.id.startsWith('pathology-tumor:')),
          result.segVolume,
        ];
      }
      activeSeg = result.segVolume;
      activeSegSource = 'preloaded';
      lastPathologyCentroidUvw = [...result.stats.centroidUvw] as Vec3;

      atlas.setSegVolume(result.segVolume);
      atlas.setSoftPosteriors(result.softPosteriors, result.softDims);
      ptRenderer?.refreshAtlasBindings();
      mprRenderer?.rebuildBindGroup();

      if (activeCt.modality === 'MR') {
        applyPresetToParams('mr-brain-cortex');
      } else if (activeCt.modality === 'CT') {
        applyPresetToParams('ct-soft-tissue-mauve');
      }

      shell.updateStudies(studies, activeCt, activePet, activeSeg);

      // Prefer explicit radiology slice pointer (e.g. "slice 84") if present, otherwise snap to maximal axial RECIST slice
      const nz = Math.max(1, activeCt.geometry.dimensions[2]);
      const recistFocus = shell.getSegmentFocusUvw(1);
      const focusUvw: Vec3 = recistFocus
        ? [recistFocus[0], recistFocus[1], recistFocus[2]]
        : [result.stats.centroidUvw[0], result.stats.centroidUvw[1], result.stats.centroidUvw[2]];
      if (result.parsed.sliceHint !== null && result.parsed.sliceHint <= nz) {
        focusUvw[2] = Math.min(0.995, Math.max(0.005, (result.parsed.sliceHint - 0.5) / nz));
      }
      lastPathologyCentroidUvw = [...focusUvw] as Vec3;

      params = {
        ...params,
        segEnabled: true,
        segOpacity: 0.92,
        segMaskMode: 'glass',
        segVisibility,
        segOrganOpacity,
        softPosteriorsEnabled: false,
        cutawayMode: 'none',
        petEnabled: activePet !== null,
        mprCrosshairUvw: focusUvw,
      };

      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
      const axialSliceNum = Math.min(nz, Math.max(1, Math.round(focusUvw[2] * nz)));
      const toastSummary = `${result.summary} · Axial ${axialSliceNum}/${nz}`;
      shell.setPathologyState({
        running: false,
        summary: toastSummary,
        hasCentroid: result.stats.lesionCount > 0,
        hasExpertSeg: expertSeg !== null,
        showingExpertSeg: false,
      });
      shell.showToast(toastSummary, 3400);
      mprDirty = true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      shell.setError(`Pathology tumor isolation failed: ${msg}`);
      shell.setPathologyState({ running: false });
    } finally {
      pathologyRunning = false;
      shell.setLoading(null);
    }
  };

  const handleFocusPathologyTumor = (): void => {
    if (!lastPathologyCentroidUvw) return;
    const nextCut: CutawayMode = params.cutawayMode === 'quad' ? 'none' : 'quad';
    params = {
      ...params,
      cutawayMode: nextCut,
      cutPlaneShading: true,
      mprCrosshairUvw: [...lastPathologyCentroidUvw] as Vec3,
    };
    ptRenderer?.updateParams(params);
    mprRenderer?.setParams(params);
    shell.updateParams(params);
    shell.showToast(
      nextCut === 'quad'
        ? 'Focused tumor with surgical Quad cutaway'
        : 'Focused tumor in 3D Glass Spotlight',
    );
    mprDirty = true;
  };

  const handleRestoreExpertSeg = (): void => {
    if (!activeCt || !atlas) return;
    const ownerStudy = studies.find((s) => s.volumes.some((v) => v.id === activeCt?.id));
    const expertSeg = ownerStudy
      ? expertSegByStudyUid.get(ownerStudy.studyInstanceUID) ?? null
      : null;
    if (!expertSeg) return;

    activeSeg = expertSeg;
    activeSegSource = 'preloaded';
    atlas.setSegVolume(expertSeg);
    ptRenderer?.refreshAtlasBindings();
    mprRenderer?.rebuildBindGroup();

    const segOrganOpacity: Record<number, number> = {};
    const segVisibility: Record<number, boolean> = {};
    for (const s of expertSeg.segmentLabels ?? []) {
      const isTumor = /(gtv|ctv|ptv|tumor|tumour|neoplasm|lesion|metasta|cancer)/i.test(s.name);
      segOrganOpacity[s.id] = isTumor ? 1.0 : 0.24;
      segVisibility[s.id] = true;
    }

    params = {
      ...params,
      segEnabled: true,
      segOpacity: 0.85,
      segMaskMode: 'glass',
      segVisibility,
      segOrganOpacity,
    };
    ptRenderer?.updateParams(params);
    mprRenderer?.setParams(params);
    shell.updateStudies(studies, activeCt, activePet, activeSeg);
    shell.updateParams(params);
    shell.setPathologyState({
      hasExpertSeg: true,
      showingExpertSeg: true,
    });
    shell.showToast('Switched to expert clinical DICOM-SEG');
    mprDirty = true;
  };

  const handleSemanticQuery = async (query: string): Promise<void> => {
    if (!activeCt) return;
    shell.setError(null);
    lastSemanticQuery = query.trim();

    const wantsTumorIsolation =
      /(tumor|tumour|neoplasm|glioblastoma|gbm|schwannoma|cancer|lesion|nodule|mass|pathology|report)/i.test(
        lastSemanticQuery,
      );
    const hasExistingTumorSeg = Boolean(
      activeSeg?.segmentLabels?.some((s) =>
        /(gtv|tumor|tumour|neoplasm|lesion|schwannoma)/i.test(s.name),
      ),
    );
    if (
      wantsTumorIsolation &&
      (!hasExistingTumorSeg || /(pathology|report|isolate.*from)/i.test(lastSemanticQuery))
    ) {
      const reportText = shell.getPathologyReportText().trim() || lastSemanticQuery;
      await handleRunPathologyIsolation(reportText);
      shell.setSemanticFeedback(`Pathology-guided 3D tumor isolation executed`);
      return;
    }

    let recipe = compileSemanticQuery(query, {
      modality: activeCt.modality,
      hasSeg: activeSeg !== null,
      segSource: activeSegSource,
      hasPet: activePet !== null,
      segmentLabels: activeSeg?.segmentLabels,
    });

    if (recipe.needsAutoAnatomy) {
      await handleRunAutoAnatomy(recipe.needsAutoAnatomy);
      if (!activeCt) return;
      recipe = compileSemanticQuery(query, {
        modality: activeCt.modality,
        hasSeg: activeSeg !== null,
        segSource: activeSegSource,
        hasPet: activePet !== null,
        segmentLabels: activeSeg?.segmentLabels,
      });
    }

    if (recipe.presetId) {
      applyPresetToParams(recipe.presetId);
    }

    params = {
      ...params,
      cutawayMode: recipe.cutawayMode ?? params.cutawayMode,
      cutPlaneShading: recipe.cutPlaneShading ?? params.cutPlaneShading,
      segEnabled: recipe.segEnabled ?? params.segEnabled,
      segMaskMode: recipe.segMaskMode ?? params.segMaskMode,
      segVisibility: recipe.segVisibility ? { ...recipe.segVisibility } : params.segVisibility,
      segOrganOpacity: recipe.segOrganOpacity
        ? { ...recipe.segOrganOpacity }
        : params.segOrganOpacity,
      softPosteriorsEnabled: recipe.softPosteriorsEnabled ?? params.softPosteriorsEnabled,
      softPosteriorWeights: recipe.softPosteriorWeights
        ? ([...recipe.softPosteriorWeights] as Vec4)
        : params.softPosteriorWeights,
      geometryBoost: recipe.geometryBoost ? { ...recipe.geometryBoost } : params.geometryBoost,
      petEnabled: recipe.petEnabled ?? params.petEnabled,
    };

    if (recipe.cameraView) {
      ptRenderer?.setCameraView(recipe.cameraView);
    }

    ptRenderer?.updateParams(params);
    mprRenderer?.setParams(params);
    shell.updateParams(params);
    shell.setSemanticFeedback(recipe.summary);
    mprDirty = true;
  };

  const shell = new AppShell(root, params, SHOWCASE_OPTIONS, {
    onParamsChange: (patch) => {
      params = {
        ...params,
        ...patch,
        clipBox: patch.clipBox
          ? {
              min: [...patch.clipBox.min] as Vec3,
              max: [...patch.clipBox.max] as Vec3,
            }
          : params.clipBox,
        mprCrosshairUvw: patch.mprCrosshairUvw
          ? ([...patch.mprCrosshairUvw] as Vec3)
          : params.mprCrosshairUvw,
      };
      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
      mprDirty = true;
    },
    onSelectPreset: (presetId) => {
      applyPresetToParams(presetId);
      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
      mprDirty = true;
    },
    onResetCamera: () => {
      ptRenderer?.resetCamera();
    },
    onCameraView: (view) => {
      ptRenderer?.setCameraView(view);
    },
    onCustomTfPointsChange: (points) => {
      params =
        points === null
          ? {
              ...params,
              customTfPoints: null,
            }
          : {
              ...params,
              customTfPoints: points,
              tfThresholdShift: 0,
              tfOpacityGain: 1.0,
            };
      ptRenderer?.updateParams(params);
      shell.updateParams(params);
    },
    onToggleSegment: (segId) => {
      const seg = activeSeg?.segmentLabels?.find((s) => s.id === segId);
      const current = params.segVisibility[segId] ?? seg?.visible ?? true;
      params = {
        ...params,
        softPosteriorsEnabled: false,
        segVisibility: {
          ...params.segVisibility,
          [segId]: !current,
        },
      };
      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
      mprDirty = true;
    },
    onSoloSegment: (segId) => {
      const labels = activeSeg?.segmentLabels;
      if (!labels || labels.length === 0) return;

      const isAlreadySolo = labels.every((s) => {
        const vis = params.segVisibility[s.id] ?? s.visible ?? true;
        return s.id === segId ? vis : !vis;
      });

      const nextVis: Record<number, boolean> = {};
      for (const s of labels) {
        nextVis[s.id] = isAlreadySolo ? true : s.id === segId;
      }

      const focusUvw = !isAlreadySolo ? shell.getSegmentFocusUvw(segId) : null;
      params = {
        ...params,
        segEnabled: true,
        softPosteriorsEnabled: false,
        segVisibility: nextVis,
        ...(focusUvw ? { mprCrosshairUvw: focusUvw } : {}),
      };
      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
      if (focusUvw && activeCt) {
        const nz = Math.max(1, activeCt.geometry.dimensions[2]);
        const sliceNum = Math.min(nz, Math.max(1, Math.round(focusUvw[2] * nz)));
        const segName = labels.find((s) => s.id === segId)?.name ?? `Segment ${segId}`;
        shell.showToast(`${segName} · Axial ${sliceNum}/${nz}`);
      }
      mprDirty = true;
    },
    onRunAutoAnatomy: (mode) => {
      void handleRunAutoAnatomy(mode);
    },
    onToggleSeedMode: (enabled, useSam = false) => {
      seedWithSamNext = enabled && useSam;
      mprRenderer?.setSeedMode(enabled);
      if (enabled) {
        shell.showToast(
          useSam
            ? 'Click inside a lesion on the Axial slice for local SlimSAM-77 AI'
            : 'Click directly inside a lesion on any 2D MPR slice',
        );
      }
    },
    onRunVlmScout: (config) => {
      void handleRunVlmScout(config);
    },
    onInstallOfflineApp: () => {
      if (deferredInstallPrompt) {
        void deferredInstallPrompt.prompt().then(() => {
          deferredInstallPrompt = null;
        });
      } else {
        shell.showToast(
          'Offline PWA ready: use browser Install / Add to Dock, or run "pnpm run build:portable" for a USB folder',
          4200,
        );
      }
    },
    onRunPathologyIsolation: (reportText) => {
      void handleRunPathologyIsolation(reportText);
    },
    onFocusPathologyTumor: () => {
      handleFocusPathologyTumor();
    },
    onRestoreExpertSeg: () => {
      handleRestoreExpertSeg();
    },
    onSemanticQuery: (query) => {
      void handleSemanticQuery(query);
    },
    onClearWand: () => {
      handleClearWand();
    },
    onApplySmartPreset: (preset) => {
      handleApplySmartPreset(preset);
    },
    onSetSegOrganOpacity: (segId, opacity) => {
      params = {
        ...params,
        segEnabled: true,
        softPosteriorsEnabled: false,
        segOrganOpacity: {
          ...params.segOrganOpacity,
          [segId]: opacity,
        },
        segVisibility: {
          ...params.segVisibility,
          [segId]: opacity > 0.01,
        },
      };
      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
      mprDirty = true;
    },
    onOpenFolder: async () => {
      shell.setError(null);
      try {
        shell.setLoading('Indexing local DICOM folder...', 5);
        const { openLocalDirectory } = await import('./ingest/localIngest');
        const study = await openLocalDirectory((p) => {
          shell.setLoading(progressToMessage(p), progressToPct(p));
        });
        if (study.volumes.length > 0) {
          activeShowcaseId = null;
          addAndActivateStudy(study);
        } else {
          shell.setError('No valid DICOM series found in selected folder.');
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          shell.setError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        shell.setLoading(null);
      }
    },
    onOpenFiles: async (files) => {
      if (files.length === 0) return;
      shell.setError(null);
      try {
        shell.setLoading(`Ingesting ${files.length} local file(s)...`, 5);
        const { ingestFileList } = await import('./ingest/localIngest');
        const study = await ingestFileList(files, (p) => {
          shell.setLoading(progressToMessage(p), progressToPct(p));
        });
        if (study.volumes.length > 0) {
          activeShowcaseId = null;
          addAndActivateStudy(study);
        } else {
          shell.setError('No valid DICOM volumes found in selected files.');
        }
      } catch (err) {
        shell.setError(err instanceof Error ? err.message : String(err));
      } finally {
        shell.setLoading(null);
      }
    },
    onDropItems: async (items) => {
      shell.setError(null);
      try {
        shell.setLoading('Reading dropped DICOM files / archives...', 5);
        const { ingestDroppedItems } = await import('./ingest/localIngest');
        const study = await ingestDroppedItems(items, (p) => {
          shell.setLoading(progressToMessage(p), progressToPct(p));
        });
        if (study.volumes.length > 0) {
          activeShowcaseId = null;
          addAndActivateStudy(study);
        } else {
          shell.setError('No valid DICOM series found in dropped items.');
        }
      } catch (err) {
        shell.setError(err instanceof Error ? err.message : String(err));
      } finally {
        shell.setLoading(null);
      }
    },
    onLoadShowcase: (sourceId) => {
      void handleLoadShowcase(sourceId);
    },
    onSelectVolume: (volumeId) => {
      const owner = studies.find((s) => s.volumes.some((v) => v.id === volumeId));
      if (owner) {
        activateStudyVolumes(owner, volumeId);
      }
    },
    onRecalcPetSuv: (weightKg, doseMBq) => {
      if (!activePet || !activeCt || !gpuCtx) return;
      recomputePetVolumeSuv(activePet, {
        patientWeightKg: weightKg,
        injectedDoseMBq: doseMBq,
      });
      const currentStudy = studies.find((s) =>
        s.volumes.some((v) => v.id === activeCt?.id),
      );
      if (currentStudy) {
        activateStudyVolumes(currentStudy, activeCt.id, params.presetId);
      }
    },
    onLayoutChange: (layout) => {
      currentLayout = layout;
      requestAnimationFrame(() => {
        ptRenderer?.resize();
        mprRenderer?.resizeAll();
        mprDirty = true;
      });
    },
    onShareView: () => {
      const shareState = collectCurrentShareState();
      const shareUrl = buildShareUrl(window.location.href, shareState);
      window.history.replaceState(null, '', shareUrl);
      const localNote =
        activeShowcaseId === null ? ' (view settings only; local DICOM stays private on device)' : '';
      if (navigator.clipboard?.writeText) {
        void navigator.clipboard.writeText(shareUrl).then(
          () => shell.showToast(`Shareable view link copied${localNote}`),
          () => shell.showToast(`URL updated in address bar${localNote}`),
        );
      } else {
        shell.showToast(`URL updated in address bar${localNote}`);
      }
    },
    onSnapshotPng: () => {
      if (!ptRenderer) return;
      void ptRenderer.captureSnapshotPng().then((dataUrl) => {
        if (!dataUrl) {
          shell.showToast('Unable to capture snapshot');
          return;
        }
        const a = document.createElement('a');
        const caseTag = shell.isPhiHidden() ? 'anonymized' : activeShowcaseId || 'local-dicom';
        a.href = dataUrl;
        a.download = `kinesis-${caseTag}-${params.presetId}.png`;
        a.click();
        shell.showToast('3D PNG snapshot saved');
      });
    },
    onToggleHidePhi: (hidePhi) => {
      shell.showToast(hidePhi ? 'Patient identifiers hidden' : 'Patient identifiers visible');
    },
  });

  const collectCurrentShareState = (): ShareViewState => {
    const cam = ptRenderer?.getCameraState();
    return {
      caseId: activeShowcaseId ?? undefined,
      presetId: params.presetId,
      cutawayMode: params.cutawayMode,
      renderMode: params.renderMode,
      layout: currentLayout,
      camera: cam ? { yaw: cam.yaw, pitch: cam.pitch, distance: cam.distance } : undefined,
      semanticQuery: lastSemanticQuery || undefined,
      hidePhi: shell.isPhiHidden() || undefined,
    };
  };

  currentLayout = shell.getLayout();

  const initialShare = parseShareStateFromLocation(window.location.search, window.location.hash);
  if (initialShare.hidePhi) {
    shell.setHidePhi(true);
  }
  if (initialShare.layout) {
    shell.setLayout(initialShare.layout);
    currentLayout = initialShare.layout;
  }

  try {
    shell.setLoading('Initializing WebGPU adapter & limits...', 10);
    gpuCtx = await initWebGPU();
  } catch (err) {
    shell.setLoading(null);
    const msg = err instanceof Error ? err.message : String(err);
    shell.setError(`WebGPU initialization failed: ${msg}`);
    shell.showWebGpuFallback(msg);
    return;
  }

  // Boot from shared URL (?zip=..., ?dicomweb=...&study=..., #case=...) or instant phantom
  if (initialShare.externalZipUrl) {
    try {
      shell.setLoading('Streaming shared DICOM ZIP archive...', 5);
      const { loadDicomZipUrl } = await import('./ingest/dicomWebLoader');
      const study = await loadDicomZipUrl(initialShare.externalZipUrl, (p) => {
        shell.setLoading(progressToMessage(p), progressToPct(p));
      });
      activeShowcaseId = null;
      addAndActivateStudy(study, initialShare.presetId, initialShare.cutawayMode);
      shell.setLoading(null);
    } catch (err) {
      shell.setLoading(null);
      shell.setError(`Failed to load shared ZIP: ${err instanceof Error ? err.message : String(err)}`);
      await handleLoadShowcase('phantom');
    }
  } else if (initialShare.externalStudyUid) {
    try {
      shell.setLoading('Streaming shared DICOMweb study...', 5);
      const { loadDicomWebStudy } = await import('./ingest/dicomWebLoader');
      const study = await loadDicomWebStudy(initialShare.externalStudyUid, {
        baseUrl: initialShare.externalDicomWebUrl || APP_CONFIG.defaultDicomWebUrl,
        onProgress: (p) => {
          shell.setLoading(progressToMessage(p), progressToPct(p));
        },
      });
      activeShowcaseId = null;
      addAndActivateStudy(study, initialShare.presetId, initialShare.cutawayMode);
      shell.setLoading(null);
    } catch (err) {
      shell.setLoading(null);
      shell.setError(`Failed to load shared DICOMweb study: ${err instanceof Error ? err.message : String(err)}`);
      await handleLoadShowcase('phantom');
    }
  } else if (initialShare.caseId) {
    await handleLoadShowcase(initialShare.caseId);
  } else {
    const loadedDefault = await handleLoadShowcase(DEFAULT_SHOWCASE_ID, { silentOnError: true });
    if (!loadedDefault) {
      await handleLoadShowcase('phantom');
    }
  }

  // Apply restored non-PHI view parameters from URL hash if present
  if (initialShare.presetId) {
    applyPresetToParams(initialShare.presetId);
  }
  if (initialShare.cutawayMode || initialShare.renderMode) {
    params = {
      ...params,
      cutawayMode: initialShare.cutawayMode ?? params.cutawayMode,
      renderMode: initialShare.renderMode ?? params.renderMode,
    };
  }
  const restoredPt = ptRenderer as PathTraceRenderer | null;
  const restoredMpr = mprRenderer as MprRenderer | null;
  if (initialShare.presetId || initialShare.cutawayMode || initialShare.renderMode) {
    restoredPt?.updateParams(params);
    restoredMpr?.setParams(params);
    shell.updateParams(params);
    mprDirty = true;
  }
  if (initialShare.camera) {
    restoredPt?.setCameraOrbit(
      initialShare.camera.yaw,
      initialShare.camera.pitch,
      initialShare.camera.distance,
    );
  }
  if (initialShare.semanticQuery) {
    await handleSemanticQuery(initialShare.semanticQuery);
  }

  // Unified render loop (sleeps cleanly at 0% GPU when tab/app is backgrounded)
  let lastHudTick = 0;
  const frameLoop = (now: number) => {
    if (document.hidden) {
      requestAnimationFrame(frameLoop);
      return;
    }
    if (ptRenderer && currentLayout !== 'mpr') {
      lastTelemetry = ptRenderer.renderFrame();
    }
    if (mprRenderer && currentLayout !== '3d' && mprDirty) {
      mprRenderer.resizeAll();
      mprRenderer.renderAll();
      shell.updateAxialOverlay(
        mprRenderer.getAxialDisplayProjection(),
        shell.getActiveRecistCaliper(),
        params.mprCrosshairUvw[2],
      );
      mprDirty = false;
    }

    if (lastTelemetry && now - lastHudTick >= 80) {
      lastHudTick = now;
      const probed = hoveredUvw && atlas ? atlas.sampleCpuAtUvw(hoveredUvw) : null;
      const telemetry: FrameTelemetry = {
        ...lastTelemetry,
        cursorWorldMm: probed ? probed.worldMm : null,
        cursorHu: probed ? probed.hu : null,
        cursorSuv: probed ? probed.suv : null,
        cursorSegLabel: probed ? probed.segLabel : null,
      };

      const dims = activeCt?.geometry.dimensions ?? [1, 1, 1];
      const uvw = params.mprCrosshairUvw;
      shell.updateTelemetry(telemetry, {
        axial: [Math.min(dims[2], Math.max(1, Math.round(uvw[2] * (dims[2] - 1)) + 1)), dims[2]],
        coronal: [Math.min(dims[1], Math.max(1, Math.round(uvw[1] * (dims[1] - 1)) + 1)), dims[1]],
        sagittal: [Math.min(dims[0], Math.max(1, Math.round(uvw[0] * (dims[0] - 1)) + 1)), dims[0]],
      });
    }

    requestAnimationFrame(frameLoop);
  };
  requestAnimationFrame(frameLoop);

  window.addEventListener('resize', () => {
    ptRenderer?.resize();
    mprRenderer?.resizeAll();
    mprDirty = true;
  });

  // Clean programmatic test/verification hook
  (window as unknown as Record<string, unknown>).__KINESIS__ = {
    loadShowcase: (id: string) => handleLoadShowcase(id),
    setPreset: (presetId: string) => {
      const preset = getPresetById(presetId);
      params = {
        ...params,
        presetId: preset.id,
        densityScale: preset.densityScale,
        brdfWeight: preset.brdfWeight,
        anisotropyG: preset.anisotropyG,
        tfThresholdShift: 0,
        tfOpacityGain: 1.0,
        customTfPoints: null,
        mprWindowCenter: preset.windowCenter,
        mprWindowWidth: preset.windowWidth,
      };
      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
      mprDirty = true;
    },
    setCutawayMode: (mode: CutawayMode) => {
      params = { ...params, cutawayMode: mode };
      ptRenderer?.updateParams(params);
      shell.updateParams(params);
    },
    setThresholdShift: (v: number) => {
      params = { ...params, tfThresholdShift: v };
      ptRenderer?.updateParams(params);
      shell.updateParams(params);
    },
    setRenderMode: (mode: RenderParams['renderMode']) => {
      params = { ...params, renderMode: mode };
      ptRenderer?.updateParams(params);
      shell.updateParams(params);
    },
    setCameraView: (view: CameraViewPreset) => {
      ptRenderer?.setCameraView(view);
    },
    setClipBox: (min: Vec3, max: Vec3) => {
      params = { ...params, clipBox: { min, max } };
      ptRenderer?.updateParams(params);
      shell.updateParams(params);
    },
    runAutoAnatomy: (mode?: AutoAnatomyMode) => handleRunAutoAnatomy(mode),
    seedLesionAtUvw: (uvw: Vec3) => handleSeedLesionAtUvw(uvw),
    runPathologyIsolation: (reportText?: string) => handleRunPathologyIsolation(reportText),
    focusPathologyTumor: () => handleFocusPathologyTumor(),
    restoreExpertSeg: () => handleRestoreExpertSeg(),
    runSemanticQuery: (q: string) => handleSemanticQuery(q),
    sampleWandAtUvw: (uvw: Vec3, isNeg = false) => handleWandSample(uvw, isNeg),
    setGeometryBoost: (patch: Partial<GeometryBoostParams>) => {
      params = {
        ...params,
        geometryBoost: { ...params.geometryBoost, ...patch },
      };
      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
    },
    setSoftPosteriorWeights: (weights: Vec4) => {
      params = {
        ...params,
        softPosteriorsEnabled: true,
        softPosteriorWeights: [...weights] as Vec4,
      };
      ptRenderer?.updateParams(params);
      mprRenderer?.setParams(params);
      shell.updateParams(params);
    },
    applySmartPreset: (id: string) => {
      const preset = [
        ...BRAIN_SMART_PRESETS,
        ...CT_SMART_PRESETS,
        ...TOTALSEG_SMART_PRESETS,
      ].find((p) => p.id === id);
      if (preset) {
        handleApplySmartPreset(preset);
      }
    },
    getTelemetry: () => lastTelemetry,
    getAtlasStats: () => atlas?.stats ?? null,
    getShareUrl: () => buildShareUrl(window.location.href, collectCurrentShareState()),
    setHidePhi: (hide: boolean) => shell.setHidePhi(hide),
    captureSnapshotPng: () => (ptRenderer ? ptRenderer.captureSnapshotPng() : Promise.resolve('')),
    getSegments: () =>
      activeSeg?.segmentLabels?.map((s) => ({ id: s.id, name: s.name, visible: s.visible })) ?? [],
    getActiveVolume: () =>
      activeCt
        ? {
            label: activeCt.label,
            modality: activeCt.modality,
            dimensions: activeCt.geometry.dimensions,
            spacingMm: activeCt.geometry.spacingMm,
            sliceCount: activeCt.sliceCount,
            loadTimeMs: activeCt.loadTimeMs,
          }
        : null,
  };
}

void bootstrap();
