import './styles.css';
import { parsePathologyReport } from '../ai/pathologyParser';
import {
  VLM_PROVIDER_PRESETS,
  isLocalEndpointUrl,
  type VlmScoutConfig,
} from '../ai/vlmSliceScout';
import { getSuggestedPrompts } from '../ai/semanticCompiler';
import {
  BRAIN_SOFT_SPECTRUM_LABELS,
  CT_SOFT_SPECTRUM_LABELS,
  type SmartAnatomyPreset,
} from '../ai/smartPresets';
import {
  computeSegmentVolumetrics,
  formatSegmentMetricsInline,
  formatSegmentMetricsTooltip,
  type AxialRecistCaliper,
  type SegmentVolumetricStats,
} from '../ai/volumetrics';
import type { AxialDisplayProjection } from '../render/mprRenderer';
import {
  CLINICAL_TF_PRESETS,
  computeRobustScalarRange,
  getPresetById,
  resolveEffectivePreset,
} from '../core/transferFunctions';
import type {
  CutawayMode,
  FrameTelemetry,
  Modality,
  RenderParams,
  SegMaskMode,
  StudyCollection,
  TransferFunctionControlPoint,
  Vec4,
  VolumeData,
} from '../core/types';
import { TransferFunctionWidget } from './transferFunctionWidget';

export type LayoutMode = 'quad' | '3d' | 'mpr';
export type AutoAnatomyMode = 'brain' | 'ct-fast' | 'ct-deep';

export interface SpectraStatus {
  hasSoftPosteriors: boolean;
  featSource: 'hessian' | 'meshnet-neural';
}

export interface ShowcaseOption {
  id: string;
  title: string;
  subtitle: string;
  badge: string;
}

export interface AutoAnatomyState {
  running: boolean;
  mode?: AutoAnatomyMode;
  message?: string;
  pct?: number;
  summary?: string | null;
  presets?: SmartAnatomyPreset[];
  activePresetId?: string | null;
}

export interface PathologyUiState {
  running?: boolean;
  summary?: string | null;
  hasCentroid?: boolean;
  hasExpertSeg?: boolean;
  showingExpertSeg?: boolean;
}

export interface AppShellCallbacks {
  onParamsChange: (patch: Partial<RenderParams>) => void;
  onSelectPreset: (presetId: string) => void;
  onResetCamera: () => void;
  onCameraView: (view: 'anterior' | 'left' | 'right' | 'superior' | 'isometric') => void;
  onCustomTfPointsChange: (points: TransferFunctionControlPoint[] | null) => void;
  onToggleSegment: (segId: number) => void;
  onSoloSegment: (segId: number) => void;
  onRunAutoAnatomy: (mode: AutoAnatomyMode) => void;
  onToggleSeedMode: (enabled: boolean, useSam?: boolean) => void;
  onRunVlmScout: (config: VlmScoutConfig) => void;
  onInstallOfflineApp: () => void;
  onRunPathologyIsolation: (reportText: string) => void;
  onFocusPathologyTumor: () => void;
  onRestoreExpertSeg: () => void;
  onSemanticQuery: (query: string) => void;
  onClearWand: () => void;
  onApplySmartPreset: (preset: SmartAnatomyPreset) => void;
  onSetSegOrganOpacity: (segId: number, opacity: number) => void;
  onOpenFolder: () => void;
  onOpenFiles: (files: File[]) => void;
  onDropItems: (items: DataTransferItemList) => void;
  onLoadShowcase: (sourceId: string) => void;
  onSelectVolume: (volumeId: string) => void;
  onRecalcPetSuv: (weightKg: number, doseMBq: number) => void;
  onLayoutChange: (layout: LayoutMode) => void;
  onShareView: () => void;
  onSnapshotPng: () => void;
  onToggleHidePhi: (hidePhi: boolean) => void;
}

type InspectorTab = 'view' | 'analysis';

interface TissueChipDef {
  label: string;
  presetId: string;
  color: string;
}

const CT_TISSUE_CHIPS: readonly TissueChipDef[] = [
  { label: 'All Anatomy', presetId: 'ct-cinematic-thorax', color: '#d98878' },
  { label: 'Brain', presetId: 'ct-brain-parenchyma', color: '#b993c9' },
  { label: 'Soft Tissue', presetId: 'ct-soft-tissue-only', color: '#d66558' },
  { label: 'Vessels', presetId: 'ct-cta-vascular', color: '#e8483c' },
  { label: 'Bone', presetId: 'ct-bone-monochrome', color: '#efe6d4' },
  { label: 'Lung', presetId: 'ct-lung-nodule', color: '#74a8cc' },
  { label: 'Translucent', presetId: 'ct-soft-tissue-mauve', color: '#c495b4' },
];

const MR_TISSUE_CHIPS: readonly TissueChipDef[] = [
  { label: 'Full Head', presetId: 'mr-whole-head', color: '#d4b5a2' },
  { label: 'Cortex', presetId: 'mr-brain-cortex', color: '#c495b4' },
  { label: 'White Matter', presetId: 'mr-white-matter', color: '#f0e4d6' },
  { label: 'Vessels', presetId: 'mr-angio-vessels', color: '#e8563c' },
];

interface SliderControl {
  input: HTMLInputElement;
  nameEl: HTMLElement;
  valueEl: HTMLElement;
  format: (v: number) => string;
}

const MPR_WINDOW_PRESETS: Array<{ label: string; center: number; width: number }> = [
  { label: 'Soft', center: 40, width: 400 },
  { label: 'Lung', center: -600, width: 1500 },
  { label: 'Bone', center: 350, width: 1800 },
  { label: 'Angio', center: 100, width: 600 },
];

const ORIENTATION_MARKERS: Record<
  'axial' | 'coronal' | 'sagittal',
  { top: string; bottom: string; left: string; right: string }
> = {
  axial: { top: 'A', bottom: 'P', left: 'R', right: 'L' },
  coronal: { top: 'S', bottom: 'I', left: 'R', right: 'L' },
  sagittal: { top: 'S', bottom: 'I', left: 'A', right: 'P' },
};

function updateRangeFill(input: HTMLInputElement): void {
  const min = Number(input.min) || 0;
  const max = Number(input.max) || 100;
  const val = Number(input.value);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  const clamped = Math.max(0, Math.min(100, pct));
  input.style.setProperty('--range-pct', `${clamped.toFixed(2)}%`);
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function isMobileViewport(): boolean {
  return typeof window !== 'undefined' && window.innerWidth <= 860;
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || target.isContentEditable;
}

export class AppShell {
  private readonly root: HTMLElement;
  private readonly callbacks: AppShellCallbacks;
  private params: RenderParams;
  private layout: LayoutMode = 'quad';
  private inspectorCollapsed = false;
  private activeTab: InspectorTab = 'view';
  private activeMobilePlane: 'axial' | 'coronal' | 'sagittal' = 'axial';
  private caseSheetOpen = false;
  private moreMenuOpen = false;
  private hidePhi = false;
  private showGpuDiagnostics = false;
  private seedModeActive = false;
  private rawStudyTitle = 'Select Case';
  private toastTimer: number | null = null;

  // Canvases
  private readonly canvas3d: HTMLCanvasElement;
  private readonly canvasAxial: HTMLCanvasElement;
  private readonly canvasCoronal: HTMLCanvasElement;
  private readonly canvasSagittal: HTMLCanvasElement;

  // Shell containers
  private readonly shellEl: HTMLElement;
  private readonly workspaceEl: HTMLElement;
  private readonly dropOverlayEl: HTMLElement;
  private readonly loadingBarEl: HTMLElement;
  private readonly loadingStatusEl: HTMLElement;
  private readonly errorBannerEl: HTMLElement;
  private readonly errorDetailEl: HTMLElement;

  // Topbar & Unified Case Sheet
  private readonly studyPillBtn: HTMLButtonElement;
  private readonly studyPillNameEl: HTMLElement;
  private readonly studyPillSepEl: HTMLElement;
  private readonly studyPillModEl: HTMLElement;
  private readonly caseSheetEl: HTMLElement;
  private readonly loadedSeriesSectionEl: HTMLElement;
  private readonly loadedSeriesListEl: HTMLElement;
  private readonly fileInput: HTMLInputElement;
  private readonly layoutBtns: Map<LayoutMode, HTMLButtonElement> = new Map();
  private readonly moreMenuBtn: HTMLButtonElement;
  private readonly moreMenuEl: HTMLElement;
  private readonly hidePhiBtn: HTMLButtonElement;
  private readonly shareBtn: HTMLButtonElement;
  private readonly diagnosticsMenuBtn: HTMLButtonElement;
  private readonly controlsToggleBtn: HTMLButtonElement;
  private readonly toastEl: HTMLElement;

  // Viewport badges & clinical overlays
  private readonly modeBadgeEl: HTMLElement;
  private readonly sppBadgeEl: HTMLElement;
  private readonly sliceBadges: Record<'axial' | 'coronal' | 'sagittal', HTMLElement>;
  private readonly axialWlBadgeEl: HTMLElement;
  private readonly axialScaleBarEl: HTMLElement;
  private readonly axialScaleLabelEl: HTMLElement;
  private readonly axialCaliperSvg: SVGSVGElement;
  private readonly mobilePlaneBtns: Map<'axial' | 'coronal' | 'sagittal', HTMLButtonElement> =
    new Map();
  private readonly mobileSliceScrubber: HTMLInputElement;
  private readonly mobileSliceCounterEl: HTMLElement;
  private readonly cutawayBtns: Map<CutawayMode, HTMLButtonElement> = new Map();
  private readonly cutFaceSwitch: HTMLButtonElement;
  private readonly advancedDetailsEl: HTMLDetailsElement;

  // Inspector tabs & panels
  private readonly tabBtns: Map<InspectorTab, HTMLButtonElement> = new Map();
  private readonly tabPanels: Map<InspectorTab, HTMLElement> = new Map();
  private readonly fusionDotEl: HTMLElement;

  // Tab 1: Layers
  private readonly semanticInput: HTMLInputElement;
  private readonly semanticChipsEl: HTMLElement;
  private readonly semanticFeedbackEl: HTMLElement;
  private readonly autoBrainBtn: HTMLButtonElement;
  private readonly autoBrainBtnText: HTMLElement;
  private readonly autoCtRowEl: HTMLElement;
  private readonly autoCtFastBtn: HTMLButtonElement;
  private readonly autoCtFastBtnText: HTMLElement;
  private readonly autoCtDeepBtn: HTMLButtonElement;
  private readonly autoCtDeepBtnText: HTMLElement;
  private readonly autoAnatomyReadyEl: HTMLElement;
  private readonly autoSummaryEl: HTMLElement;
  private readonly caseMetaSectionEl: HTMLElement;
  private readonly caseMetaSourceEl: HTMLElement;
  private readonly caseMetaGridEl: HTMLElement;
  private readonly seedLesionBtn: HTMLButtonElement;
  private readonly samLesionBtn: HTMLButtonElement;
  private readonly seedHintEl: HTMLElement;
  private readonly vlmRunBtn: HTMLButtonElement;
  private readonly vlmStatusEl: HTMLElement;
  private seedUseSam = false;
  private readonly pathSourceEl: HTMLElement;
  private readonly pathTextarea: HTMLTextAreaElement;
  private readonly pathChipsEl: HTMLElement;
  private readonly pathIsolateBtn: HTMLButtonElement;
  private readonly pathFocusBtn: HTMLButtonElement;
  private readonly pathExpertBtn: HTMLButtonElement;
  private readonly pathSummaryEl: HTMLElement;
  private readonly layersMaskModeBtns: Map<SegMaskMode, HTMLButtonElement> = new Map();
  private readonly smartPresetsEl: HTMLElement;
  private readonly smartPresetBtns: Map<string, HTMLButtonElement> = new Map();
  private readonly tissueChipsEl: HTMLElement;
  private readonly tissueChipBtns: Map<string, HTMLButtonElement> = new Map();
  private readonly presetSelect: HTMLSelectElement;
  private readonly tfWidget: TransferFunctionWidget;
  private readonly tfThresholdSlider: SliderControl;
  private readonly tfOpacityGainSlider: SliderControl;
  private readonly mprWindowSectionEl: HTMLElement;
  private readonly mprWindowBtns: Array<{ btn: HTMLButtonElement; center: number; width: number }> = [];

  // Tab 2: Spectra
  private readonly softPosteriorsSwitch: HTMLButtonElement;
  private readonly softPosteriorsBadgeEl: HTMLElement;
  private readonly softWeightSliders: SliderControl[] = [];
  private readonly wandSwitch: HTMLButtonElement;
  private readonly wandFeatBadgeEl: HTMLElement;
  private readonly wandStatusEl: HTMLElement;
  private readonly wandSpecificitySlider: SliderControl;
  private readonly wandGlassSwitch: HTMLButtonElement;
  private readonly geomChipBtns: Map<'vesselness' | 'sheetness' | 'blobness' | 'edgeGlass', HTMLButtonElement> =
    new Map();
  private readonly geomVesselSlider: SliderControl;
  private readonly geomSheetSlider: SliderControl;
  private readonly geomBlobSlider: SliderControl;
  private readonly geomEdgeGlassSlider: SliderControl;

  // Tab 2: Optics
  private readonly renderModeBtns: Map<RenderParams['renderMode'], HTMLButtonElement> = new Map();
  private readonly denoiserSwitch: HTMLButtonElement;
  private readonly densitySlider: SliderControl;
  private readonly exposureSlider: SliderControl;
  private readonly brdfSlider: SliderControl;
  private readonly lightAzimuthSlider: SliderControl;
  private readonly clipXSlider: SliderControl;
  private readonly clipYSlider: SliderControl;
  private readonly clipZSlider: SliderControl;
  private readonly mprBlendBtns: Map<RenderParams['mprBlendMode'], HTMLButtonElement> = new Map();
  private readonly mprSlabSlider: SliderControl;

  // Tab 3: Fusion
  private readonly petSectionEl: HTMLElement;
  private readonly petSwitch: HTMLButtonElement;
  private readonly petOpacitySlider: SliderControl;
  private readonly petSuvMinSlider: SliderControl;
  private readonly petSuvMaxSlider: SliderControl;
  private readonly petWeightInput: HTMLInputElement;
  private readonly petDoseInput: HTMLInputElement;
  private readonly petWarningEl: HTMLElement;
  private readonly segSectionEl: HTMLElement;
  private readonly segSwitch: HTMLButtonElement;
  private readonly fusionMaskModeBtns: Map<SegMaskMode, HTMLButtonElement> = new Map();
  private readonly segListEl: HTMLElement;
  private readonly segRowEls: Map<
    number,
    { row: HTMLElement; eyeEl: HTMLElement; slider: HTMLInputElement; defaultOpacity: number; defaultVisible: boolean; name: string }
  > = new Map();
  private readonly fusionEmptyEl: HTMLElement;

  // Bottom 24px telemetry bar
  private readonly telHintEl: HTMLElement;
  private readonly telProbeEl: HTMLElement;
  private readonly telRightEl: HTMLElement;

  // State
  private activeCtScalars: VolumeData['scalars'] | null = null;
  private activeCtModality: Modality = 'CT';
  private hasActivePet = false;
  private activeCtRobustRange: [number, number] = [-1024, 2048];
  private activeSegLabels: VolumeData['segmentLabels'] = undefined;
  private activeSegMetrics: Map<number, SegmentVolumetricStats> = new Map();
  private autoAnatomyRunning = false;
  private autoAnatomyRunningMode: AutoAnatomyMode | null = null;
  private autoAnatomySummary: string | null = null;
  private autoAnatomyPresets: SmartAnatomyPreset[] = [];
  private autoAnatomyActivePresetId: string | null = null;
  private spectraStatus: SpectraStatus = {
    hasSoftPosteriors: false,
    featSource: 'hessian',
  };
  private dragDepth = 0;

  constructor(
    root: HTMLElement,
    initialParams: RenderParams,
    showcases: ShowcaseOption[],
    callbacks: AppShellCallbacks,
  ) {
    this.root = root;
    this.callbacks = callbacks;
    this.params = {
      ...initialParams,
      segMaskMode: initialParams.segMaskMode ?? 'overlay',
      segOrganOpacity: { ...(initialParams.segOrganOpacity ?? {}) },
      segVisibility: { ...(initialParams.segVisibility ?? {}) },
      clipBox: {
        min: [...initialParams.clipBox.min] as [number, number, number],
        max: [...initialParams.clipBox.max] as [number, number, number],
      },
      mprCrosshairUvw: [...initialParams.mprCrosshairUvw] as [number, number, number],
    };

    this.root.innerHTML = '';

    // Mobile-first boot defaults: open full-bleed 3D with collapsed bottom-sheet inspector
    if (isMobileViewport()) {
      this.inspectorCollapsed = true;
      this.layout = '3d';
    }

    this.shellEl = el('div', 'kinesis-app');
    this.shellEl.dataset.inspector = this.inspectorCollapsed ? 'collapsed' : 'open';
    this.root.appendChild(this.shellEl);

    // 40px Borderless Canvas-First Topbar
    const topbar = el('header', 'topbar');

    const topLeft = el('div', 'topbar__left');

    // Clean MK geometric monogram
    const monogram = el('div', 'topbar__monogram');
    monogram.title = 'Kinesis Spatial Radiology';
    monogram.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect x="1.25" y="1.25" width="21.5" height="21.5" rx="5" stroke="rgba(255,255,255,0.12)" stroke-width="1"/>
      <path d="M5.5 16.5V7.5L9.5 13L13.5 7.5V16.5" stroke="rgba(255,255,255,0.88)" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M16 7.5V16.5M19.5 7.5L16 12L19.5 16.5" stroke="#c495b4" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`;
    topLeft.appendChild(monogram);

    // Unified Study & Case Pill + Floating Command Sheet
    const caseWrap = el('div', 'case-trigger-wrap');

    this.studyPillBtn = el('button', 'study-pill');
    this.studyPillBtn.type = 'button';
    this.studyPillBtn.title = 'Switch case, series, or import DICOM (K)';
    this.studyPillBtn.setAttribute('aria-haspopup', 'dialog');
    this.studyPillBtn.setAttribute('aria-expanded', 'false');

    this.studyPillNameEl = el('span', 'study-pill__name', 'Select Case');
    this.studyPillSepEl = el('span', 'study-pill__sep', '·');
    this.studyPillModEl = el('span', 'study-pill__mod', 'DICOM');
    const pillCaret = el('span', 'study-pill__caret', '▾');

    this.studyPillBtn.appendChild(this.studyPillNameEl);
    this.studyPillBtn.appendChild(this.studyPillSepEl);
    this.studyPillBtn.appendChild(this.studyPillModEl);
    this.studyPillBtn.appendChild(pillCaret);
    caseWrap.appendChild(this.studyPillBtn);

    // Floating Case & Import Command Sheet
    this.caseSheetEl = el('div', 'case-sheet is-hidden');
    this.caseSheetEl.setAttribute('role', 'dialog');
    this.caseSheetEl.setAttribute('aria-label', 'Cases and DICOM import');

    // Loaded Series Switcher Strip (hidden unless multiple volumes exist)
    this.loadedSeriesSectionEl = el('div', 'case-sheet__section is-hidden');
    this.loadedSeriesSectionEl.appendChild(el('div', 'case-sheet__label', 'Loaded Series'));
    this.loadedSeriesListEl = el('div', 'case-sheet__series');
    this.loadedSeriesSectionEl.appendChild(this.loadedSeriesListEl);
    this.caseSheetEl.appendChild(this.loadedSeriesSectionEl);

    // Sample Scans list
    const sampleHeader = el('div', 'case-sheet__label');
    sampleHeader.style.padding = '10px 12px 2px';
    sampleHeader.style.marginBottom = '0';
    sampleHeader.appendChild(el('span', undefined, 'Sample Scans'));
    sampleHeader.appendChild(el('span', 'kbd', 'K'));
    this.caseSheetEl.appendChild(sampleHeader);

    const caseList = el('div', 'case-sheet__list');
    for (const sc of showcases) {
      const row = el('button', 'case-row');
      row.type = 'button';
      const info = el('div');
      info.style.minWidth = '0';
      info.appendChild(el('div', 'case-row__title', sc.title));
      info.appendChild(el('div', 'case-row__sub', sc.subtitle));
      row.appendChild(info);
      row.appendChild(el('span', 'case-row__badge', sc.badge));
      row.addEventListener('click', () => {
        this.setCaseSheetOpen(false);
        this.callbacks.onLoadShowcase(sc.id);
      });
      caseList.appendChild(row);
    }
    this.caseSheetEl.appendChild(caseList);

    // Footer Import Bar
    const sheetFooter = el('div', 'case-sheet__footer');
    const footerActions = el('div', 'case-sheet__actions');

    const openFolderBtn = el('button', 'btn', 'Open Folder');
    openFolderBtn.type = 'button';
    openFolderBtn.addEventListener('click', () => {
      this.setCaseSheetOpen(false);
      this.callbacks.onOpenFolder();
    });
    footerActions.appendChild(openFolderBtn);

    const openFilesBtn = el('button', 'btn', 'Open ZIP / Files');
    openFilesBtn.type = 'button';
    this.fileInput = el('input');
    this.fileInput.type = 'file';
    this.fileInput.multiple = true;
    this.fileInput.accept = '.dcm,.dicom,.zip,.nii,.nii.gz';
    this.fileInput.className = 'sr-only';
    this.fileInput.addEventListener('change', () => {
      if (this.fileInput.files && this.fileInput.files.length > 0) {
        this.callbacks.onOpenFiles(Array.from(this.fileInput.files));
        this.fileInput.value = '';
      }
    });
    openFilesBtn.addEventListener('click', () => {
      this.setCaseSheetOpen(false);
      this.fileInput.click();
    });
    footerActions.appendChild(openFilesBtn);
    footerActions.appendChild(this.fileInput);

    sheetFooter.appendChild(footerActions);
    sheetFooter.appendChild(el('div', 'case-sheet__hint', 'Drop DICOM folder or ZIP anywhere'));
    sheetFooter.appendChild(
      el('div', 'case-sheet__ruo', 'Research use only · Not for clinical diagnosis'),
    );
    this.caseSheetEl.appendChild(sheetFooter);

    this.studyPillBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.setCaseSheetOpen(!this.caseSheetOpen);
    });
    document.addEventListener('click', (e) => {
      if (this.caseSheetOpen && !caseWrap.contains(e.target as Node)) {
        this.setCaseSheetOpen(false);
      }
    });

    caseWrap.appendChild(this.caseSheetEl);
    topLeft.appendChild(caseWrap);
    topbar.appendChild(topLeft);

    // Center: Clean 3-way layout switcher
    const topCenter = el('div', 'topbar__center');
    const layoutSwitch = el('div', 'layout-switch');
    layoutSwitch.setAttribute('role', 'group');
    layoutSwitch.setAttribute('aria-label', 'Viewport layout');
    const layoutOptions: Array<{
      id: LayoutMode;
      label: string;
      mobileLabel?: string;
      key: string;
    }> = [
      { id: 'quad', label: 'Split', mobileLabel: 'Split', key: '1' },
      { id: '3d', label: '3D', key: '2' },
      { id: 'mpr', label: 'MPR', key: '3' },
    ];
    for (const opt of layoutOptions) {
      const btn = el('button', 'layout-switch__btn');
      btn.type = 'button';
      if (opt.mobileLabel) {
        btn.appendChild(el('span', 'layout-label--desktop', opt.label));
        btn.appendChild(el('span', 'layout-label--mobile', opt.mobileLabel));
      } else {
        btn.textContent = opt.label;
      }
      btn.title = `${opt.label} layout (${opt.key})`;
      btn.setAttribute('aria-pressed', String(opt.id === this.layout));
      if (opt.id === this.layout) btn.classList.add('is-active');
      btn.addEventListener('click', () => this.setLayout(opt.id));
      layoutSwitch.appendChild(btn);
      this.layoutBtns.set(opt.id, btn);
    }
    topCenter.appendChild(layoutSwitch);
    topbar.appendChild(topCenter);

    // Right: Loading status (when active) + Quiet Overflow Menu + Panel Toggle
    const topRight = el('div', 'topbar__right');

    this.loadingStatusEl = el('span', 'topbar__loading is-hidden');
    topRight.appendChild(this.loadingStatusEl);

    const moreWrap = el('div', 'more-menu-wrap');
    this.moreMenuBtn = el('button', 'topbar__icon-btn', '···');
    this.moreMenuBtn.type = 'button';
    this.moreMenuBtn.title = 'More actions (Hide PHI, Share, Export PNG, Diagnostics)';
    this.moreMenuBtn.setAttribute('aria-haspopup', 'menu');
    this.moreMenuBtn.setAttribute('aria-expanded', 'false');

    this.moreMenuEl = el('div', 'more-menu is-hidden');
    this.moreMenuEl.setAttribute('role', 'menu');

    this.hidePhiBtn = el('button', 'more-menu__item', 'Hide patient ID');
    this.hidePhiBtn.type = 'button';
    this.hidePhiBtn.setAttribute('role', 'menuitemcheckbox');
    this.hidePhiBtn.setAttribute('aria-checked', 'false');
    this.hidePhiBtn.addEventListener('click', () => {
      this.setHidePhi(!this.hidePhi);
      this.callbacks.onToggleHidePhi(this.hidePhi);
      this.setMoreMenuOpen(false);
    });
    this.moreMenuEl.appendChild(this.hidePhiBtn);

    this.shareBtn = el('button', 'more-menu__item', 'Copy share link');
    this.shareBtn.type = 'button';
    this.shareBtn.setAttribute('role', 'menuitem');
    this.shareBtn.addEventListener('click', () => {
      this.setMoreMenuOpen(false);
      this.callbacks.onShareView();
    });
    this.moreMenuEl.appendChild(this.shareBtn);

    const exportPngBtn = el('button', 'more-menu__item', 'Export 3D PNG');
    exportPngBtn.type = 'button';
    exportPngBtn.setAttribute('role', 'menuitem');
    exportPngBtn.addEventListener('click', () => {
      this.setMoreMenuOpen(false);
      this.callbacks.onSnapshotPng();
    });
    this.moreMenuEl.appendChild(exportPngBtn);

    const installOfflineBtn = el('button', 'more-menu__item', 'Install offline app');
    installOfflineBtn.type = 'button';
    installOfflineBtn.setAttribute('role', 'menuitem');
    installOfflineBtn.addEventListener('click', () => {
      this.setMoreMenuOpen(false);
      this.callbacks.onInstallOfflineApp();
    });
    this.moreMenuEl.appendChild(installOfflineBtn);

    this.moreMenuEl.appendChild(el('div', 'more-menu__sep'));

    this.diagnosticsMenuBtn = el('button', 'more-menu__item', 'GPU diagnostics');
    this.diagnosticsMenuBtn.type = 'button';
    this.diagnosticsMenuBtn.setAttribute('role', 'menuitemcheckbox');
    this.diagnosticsMenuBtn.setAttribute('aria-checked', 'false');
    this.diagnosticsMenuBtn.addEventListener('click', () => {
      this.setGpuDiagnosticsVisible(!this.showGpuDiagnostics);
      this.setMoreMenuOpen(false);
    });
    this.moreMenuEl.appendChild(this.diagnosticsMenuBtn);

    this.moreMenuBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.setMoreMenuOpen(!this.moreMenuOpen);
    });
    document.addEventListener('click', (e) => {
      if (this.moreMenuOpen && !moreWrap.contains(e.target as Node)) {
        this.setMoreMenuOpen(false);
      }
    });

    moreWrap.appendChild(this.moreMenuBtn);
    moreWrap.appendChild(this.moreMenuEl);
    topRight.appendChild(moreWrap);

    this.controlsToggleBtn = el('button', 'controls-toggle', 'Panel');
    this.controlsToggleBtn.type = 'button';
    this.controlsToggleBtn.title = 'Toggle side panel (I)';
    this.controlsToggleBtn.setAttribute('aria-pressed', String(!this.inspectorCollapsed));
    this.controlsToggleBtn.addEventListener('click', () => this.toggleInspector());
    topRight.appendChild(this.controlsToggleBtn);

    topbar.appendChild(topRight);
    this.shellEl.appendChild(topbar);

    // Workspace (4 WebGPU Canvases)
    this.workspaceEl = el('main', 'workspace');
    this.workspaceEl.dataset.layout = this.layout;
    this.workspaceEl.dataset.mobilePlane = this.activeMobilePlane;

    // 3D Viewport
    const vp3d = el('section', 'viewport viewport--3d');
    this.canvas3d = el('canvas');
    vp3d.appendChild(this.canvas3d);

    this.modeBadgeEl = el('div', 'viewport__label', this.formatRenderMode(this.params.renderMode));
    vp3d.appendChild(this.modeBadgeEl);

    const meta3d = el('div', 'viewport__meta');
    this.sppBadgeEl = el('span', 'is-hidden');
    this.setBadgePair(this.sppBadgeEl, '0', ' spp');
    meta3d.appendChild(this.sppBadgeEl);
    vp3d.appendChild(meta3d);

    // Minimal Floating 3D Camera Dock (camera orientation presets only)
    const vpDock = el('div', 'vp-dock');
    vpDock.setAttribute('role', 'toolbar');
    vpDock.setAttribute('aria-label', '3D camera orientation');

    const camGroup = el('div', 'vp-dock__group');
    const camAngles: Array<{
      view: 'anterior' | 'left' | 'right' | 'superior' | 'isometric';
      label: string;
      title: string;
    }> = [
      { view: 'anterior', label: 'A', title: 'Anterior view' },
      { view: 'left', label: 'L', title: 'Left lateral view' },
      { view: 'right', label: 'R', title: 'Right lateral view' },
      { view: 'superior', label: 'S', title: 'Superior view' },
      { view: 'isometric', label: '3/4', title: '3/4 Isometric view' },
    ];
    for (const cam of camAngles) {
      const btn = el('button', 'vp-dock__btn', cam.label);
      btn.type = 'button';
      btn.title = cam.title;
      btn.addEventListener('click', () => this.callbacks.onCameraView(cam.view));
      camGroup.appendChild(btn);
    }
    const resetCamBtn = el('button', 'vp-dock__btn', 'Reset');
    resetCamBtn.type = 'button';
    resetCamBtn.title = 'Reset 3D camera (R)';
    resetCamBtn.addEventListener('click', () => this.callbacks.onResetCamera());
    camGroup.appendChild(resetCamBtn);

    vpDock.appendChild(camGroup);
    vp3d.appendChild(vpDock);

    this.workspaceEl.appendChild(vp3d);

    // MPR Viewports
    const axialVp = this.createMprViewport('axial', 'Axial');
    const coronalVp = this.createMprViewport('coronal', 'Coronal');
    const sagittalVp = this.createMprViewport('sagittal', 'Sagittal');

    // Clinical Axial Overlays: WL/WW readout, calibrated mm scale bar & RECIST 1.1 SVG calipers
    this.axialWlBadgeEl = el('div', 'viewport__wl', 'W 400 · L 40');
    axialVp.container.appendChild(this.axialWlBadgeEl);

    const scaleWrap = el('div', 'viewport__scale is-hidden');
    this.axialScaleBarEl = el('div', 'viewport__scale-bar');
    this.axialScaleLabelEl = el('span', 'viewport__scale-label', '50 mm');
    scaleWrap.appendChild(this.axialScaleBarEl);
    scaleWrap.appendChild(this.axialScaleLabelEl);
    axialVp.container.appendChild(scaleWrap);

    this.axialCaliperSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    this.axialCaliperSvg.setAttribute('class', 'viewport__caliper-svg');
    this.axialCaliperSvg.setAttribute('aria-hidden', 'true');
    axialVp.container.appendChild(this.axialCaliperSvg);

    this.canvasAxial = axialVp.canvas;
    this.canvasCoronal = coronalVp.canvas;
    this.canvasSagittal = sagittalVp.canvas;
    this.sliceBadges = {
      axial: axialVp.sliceBadge,
      coronal: coronalVp.sliceBadge,
      sagittal: sagittalVp.sliceBadge,
    };

    this.workspaceEl.appendChild(axialVp.container);
    this.workspaceEl.appendChild(coronalVp.container);
    this.workspaceEl.appendChild(sagittalVp.container);

    // Mobile-only MPR Plane Switcher + Thumb Slice Scrubber Bar (hidden on desktop)
    const mobileMprBar = el('div', 'mobile-mpr-bar');
    const mobilePlaneSwitch = el('div', 'mobile-plane-switch');
    mobilePlaneSwitch.setAttribute('role', 'group');
    mobilePlaneSwitch.setAttribute('aria-label', 'Active MPR plane');
    const planeDefs: Array<{ id: 'axial' | 'coronal' | 'sagittal'; label: string }> = [
      { id: 'axial', label: 'Axial' },
      { id: 'coronal', label: 'Coronal' },
      { id: 'sagittal', label: 'Sagittal' },
    ];
    for (const p of planeDefs) {
      const btn = el('button', `mobile-plane-btn mobile-plane-btn--${p.id}`, p.label);
      btn.type = 'button';
      const active = p.id === this.activeMobilePlane;
      btn.setAttribute('aria-pressed', String(active));
      if (active) btn.classList.add('is-active');
      btn.addEventListener('click', () => this.setActiveMobilePlane(p.id));
      mobilePlaneSwitch.appendChild(btn);
      this.mobilePlaneBtns.set(p.id, btn);
    }
    mobileMprBar.appendChild(mobilePlaneSwitch);

    const scrubberWrap = el('div', 'mobile-scrubber-wrap');
    this.mobileSliceScrubber = el('input', 'mobile-slice-scrubber');
    this.mobileSliceScrubber.type = 'range';
    this.mobileSliceScrubber.min = '0';
    this.mobileSliceScrubber.max = '1';
    this.mobileSliceScrubber.step = '0.002';
    this.mobileSliceScrubber.value = String(this.params.mprCrosshairUvw[2]);
    this.mobileSliceScrubber.setAttribute('aria-label', 'Scrub MPR slice');
    updateRangeFill(this.mobileSliceScrubber);
    this.mobileSliceScrubber.addEventListener('input', () => {
      const val = Number(this.mobileSliceScrubber.value);
      updateRangeFill(this.mobileSliceScrubber);
      const axis = this.getPlaneAxis(this.activeMobilePlane);
      const next: [number, number, number] = [
        this.params.mprCrosshairUvw[0],
        this.params.mprCrosshairUvw[1],
        this.params.mprCrosshairUvw[2],
      ];
      next[axis] = Math.max(0, Math.min(1, val));
      this.callbacks.onParamsChange({ mprCrosshairUvw: next });
    });
    scrubberWrap.appendChild(this.mobileSliceScrubber);
    this.mobileSliceCounterEl = el('span', 'mobile-slice-counter', '0/0');
    scrubberWrap.appendChild(this.mobileSliceCounterEl);
    mobileMprBar.appendChild(scrubberWrap);
    this.workspaceEl.appendChild(mobileMprBar);

    // Loading bar pinned to top of workspace
    this.loadingBarEl = el('div', 'loading-bar is-hidden');
    this.loadingBarEl.appendChild(el('div', 'loading-bar__fill'));
    this.workspaceEl.appendChild(this.loadingBarEl);

    this.shellEl.appendChild(this.workspaceEl);

    // Mobile Sheet Backdrop (hidden on desktop) + Inspector Rail / Bottom Sheet
    const sheetBackdrop = el('div', 'sheet-backdrop');
    sheetBackdrop.setAttribute('aria-hidden', 'true');
    sheetBackdrop.addEventListener('click', () => {
      if (!this.inspectorCollapsed) {
        this.setInspectorCollapsed(true);
      }
    });
    this.shellEl.appendChild(sheetBackdrop);

    const rail = el('aside', 'inspector-rail');

    // Mobile-only top drag-handle & close bar (hidden on desktop)
    const sheetHeader = el('div', 'sheet-header');
    const sheetHandleBtn = el('button', 'sheet-handle');
    sheetHandleBtn.type = 'button';
    sheetHandleBtn.setAttribute('aria-label', 'Collapse inspector sheet');
    sheetHandleBtn.appendChild(el('span', 'sheet-handle__pill'));
    sheetHandleBtn.addEventListener('click', () => this.setInspectorCollapsed(true));
    let handleSwipeStartY: number | null = null;
    sheetHandleBtn.addEventListener('pointerdown', (e) => {
      handleSwipeStartY = e.clientY;
    });
    sheetHandleBtn.addEventListener('pointerup', (e) => {
      if (handleSwipeStartY !== null && e.clientY - handleSwipeStartY > 28) {
        this.setInspectorCollapsed(true);
      }
      handleSwipeStartY = null;
    });
    sheetHeader.appendChild(sheetHandleBtn);

    const sheetCloseBtn = el('button', 'sheet-close-btn', '×');
    sheetCloseBtn.type = 'button';
    sheetCloseBtn.setAttribute('aria-label', 'Close controls');
    sheetCloseBtn.addEventListener('click', () => this.setInspectorCollapsed(true));
    sheetHeader.appendChild(sheetCloseBtn);
    rail.appendChild(sheetHeader);

    const tabsBar = el('div', 'inspector-tabs');
    tabsBar.setAttribute('role', 'tablist');
    tabsBar.setAttribute('aria-label', 'Inspector panels');

    this.fusionDotEl = el('span', 'tab-dot is-hidden');
    const tabDefs: Array<{ id: InspectorTab; label: string }> = [
      { id: 'view', label: 'View' },
      { id: 'analysis', label: 'Analysis' },
    ];
    for (const t of tabDefs) {
      const btn = el('button', 'inspector-tab');
      btn.type = 'button';
      btn.setAttribute('role', 'tab');
      btn.setAttribute('aria-selected', String(t.id === this.activeTab));
      if (t.id === this.activeTab) btn.classList.add('is-active');
      btn.appendChild(el('span', undefined, t.label));
      if (t.id === 'analysis') {
        btn.appendChild(this.fusionDotEl);
      }
      btn.addEventListener('click', () => this.setActiveTab(t.id));
      tabsBar.appendChild(btn);
      this.tabBtns.set(t.id, btn);
    }
    rail.appendChild(tabsBar);

    const railBody = el('div', 'inspector__body');

    // Tab 1: View (Calm, uncluttered primary clinical controls)
    const viewPanel = el('div', 'inspector-panel');
    viewPanel.setAttribute('role', 'tabpanel');

    // 1. Clean 2-column Tissue Presets
    const tissueSection = el('section', 'inspector__section');
    tissueSection.appendChild(el('div', 'inspector__label', 'Presets'));
    this.tissueChipsEl = el('div', 'preset-grid');
    tissueSection.appendChild(this.tissueChipsEl);
    this.renderTissueChips('CT');
    viewPanel.appendChild(tissueSection);

    // 2. Window & Opacity + Collapsible Custom Transfer Curve
    const windowOpacitySection = el('section', 'inspector__section');
    windowOpacitySection.appendChild(el('div', 'inspector__label', 'Window & Opacity'));

    this.mprWindowSectionEl = el('div', 'mpr-window-block');
    const mprStrip = el('div', 'mpr-strip');
    for (const wp of MPR_WINDOW_PRESETS) {
      const btn = el('button', 'mpr-strip__btn', wp.label);
      btn.type = 'button';
      btn.title = `W ${wp.width} / L ${wp.center}`;
      btn.addEventListener('click', () => {
        this.callbacks.onParamsChange({
          mprWindowCenter: wp.center,
          mprWindowWidth: wp.width,
        });
      });
      mprStrip.appendChild(btn);
      this.mprWindowBtns.push({ btn, center: wp.center, width: wp.width });
    }
    this.mprWindowSectionEl.appendChild(mprStrip);
    windowOpacitySection.appendChild(this.mprWindowSectionEl);

    this.tfThresholdSlider = this.createSlider(
      'Threshold',
      -0.4,
      0.4,
      0.01,
      this.params.tfThresholdShift,
      (v) => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`,
      (v) => this.callbacks.onParamsChange({ tfThresholdShift: v }),
    );
    windowOpacitySection.appendChild(this.tfThresholdSlider.input.closest('.field')!);

    this.tfOpacityGainSlider = this.createSlider(
      'Opacity',
      0.25,
      2.2,
      0.05,
      this.params.tfOpacityGain,
      (v) => `${v.toFixed(2)}×`,
      (v) => this.callbacks.onParamsChange({ tfOpacityGain: v }),
    );
    windowOpacitySection.appendChild(this.tfOpacityGainSlider.input.closest('.field')!);

    const curveDetails = el('details', 'disclosure');
    curveDetails.appendChild(el('summary', 'disclosure__summary', 'Custom transfer curve'));
    const curveBody = el('div', 'disclosure__body');

    this.presetSelect = el('select', 'select');
    this.presetSelect.title = 'All clinical transfer function presets';
    for (const preset of CLINICAL_TF_PRESETS) {
      const opt = el('option', undefined, preset.name);
      opt.value = preset.id;
      this.presetSelect.appendChild(opt);
    }
    this.presetSelect.addEventListener('change', () => {
      this.callbacks.onSelectPreset(this.presetSelect.value);
    });
    curveBody.appendChild(this.presetSelect);

    const tfHost = el('div');
    curveBody.appendChild(tfHost);
    this.tfWidget = new TransferFunctionWidget(tfHost, {
      onPointsChange: (pts) => this.callbacks.onCustomTfPointsChange(pts),
    });

    const tfActions = el('div', 'tf-actions');
    tfActions.appendChild(el('span', 'tf-actions__hint', 'Drag points · double-click to add'));
    const resetCurveBtn = el('button', 'btn btn--micro', 'Reset');
    resetCurveBtn.type = 'button';
    resetCurveBtn.addEventListener('click', () => {
      this.callbacks.onCustomTfPointsChange(null);
      this.callbacks.onParamsChange({
        customTfPoints: null,
        tfThresholdShift: 0,
        tfOpacityGain: 1,
      });
    });
    tfActions.appendChild(resetCurveBtn);
    curveBody.appendChild(tfActions);
    curveDetails.appendChild(curveBody);
    windowOpacitySection.appendChild(curveDetails);
    viewPanel.appendChild(windowOpacitySection);

    // 3. 3D Cutaway Section (inline clean segmented control)
    const cutawaySection = el('section', 'inspector__section');
    cutawaySection.appendChild(el('div', 'inspector__label', '3D Cutaway'));

    const cutawaySeg = el('div', 'segmented');
    cutawaySeg.style.width = '100%';
    const cutawayOptions: Array<{ mode: CutawayMode; label: string; title: string }> = [
      { mode: 'none', label: 'Full', title: 'Full 3D volume (Space toggles Quad)' },
      { mode: 'half', label: 'Half', title: 'Half-plane surgical cutaway' },
      { mode: 'quad', label: 'Quad', title: 'Surgical octant cutaway (Space)' },
      { mode: 'slab', label: 'Slab', title: 'Volumetric slab around crosshair' },
    ];
    for (const opt of cutawayOptions) {
      const btn = el('button', 'segmented__item', opt.label);
      btn.type = 'button';
      btn.title = opt.title;
      btn.setAttribute('aria-pressed', String(opt.mode === this.params.cutawayMode));
      btn.addEventListener('click', () => {
        this.callbacks.onParamsChange({ cutawayMode: opt.mode });
      });
      cutawaySeg.appendChild(btn);
      this.cutawayBtns.set(opt.mode, btn);
    }
    cutawaySection.appendChild(cutawaySeg);

    const cutFaceRow = el('div', 'field__row field__row--spaced');
    cutFaceRow.appendChild(el('span', 'field__name', 'Diagnostic cut plane'));
    this.cutFaceSwitch = this.createSwitch(this.params.cutPlaneShading, (checked) => {
      this.callbacks.onParamsChange({ cutPlaneShading: checked });
    });
    cutFaceRow.appendChild(this.cutFaceSwitch);
    cutawaySection.appendChild(cutFaceRow);
    viewPanel.appendChild(cutawaySection);

    // 4. Advanced Rendering & Experimental Optics (collapsed by default)
    const advSection = el('section', 'inspector__section');
    this.advancedDetailsEl = el('details', 'disclosure');
    this.advancedDetailsEl.appendChild(el('summary', 'disclosure__summary', 'Advanced rendering'));
    const advBody = el('div', 'disclosure__body');

    // Natural-language quick command bar (inside Advanced, hotkey '/' opens it)
    const semanticForm = el('form', 'semantic-bar');
    this.semanticInput = el('input', 'semantic-input');
    this.semanticInput.type = 'text';
    this.semanticInput.placeholder = 'Quick view command (e.g. bone only, vessels)...';
    this.semanticInput.setAttribute('aria-label', 'Quick view command');
    this.semanticInput.autocomplete = 'off';
    this.semanticInput.spellcheck = false;
    const semanticSubmitBtn = el('button', 'semantic-submit', '↵');
    semanticSubmitBtn.type = 'submit';
    semanticForm.appendChild(this.semanticInput);
    semanticForm.appendChild(semanticSubmitBtn);
    advBody.appendChild(semanticForm);

    this.semanticChipsEl = el('div', 'semantic-chips is-hidden');
    advBody.appendChild(this.semanticChipsEl);
    this.semanticFeedbackEl = el('div', 'semantic-feedback is-hidden');
    advBody.appendChild(this.semanticFeedbackEl);

    semanticForm.addEventListener('submit', (e) => {
      e.preventDefault();
      const q = this.semanticInput.value.trim();
      if (!q) return;
      this.semanticChipsEl.classList.add('is-hidden');
      this.callbacks.onSemanticQuery(q);
    });
    this.semanticInput.addEventListener('focus', () => {
      this.renderSemanticChips();
      this.semanticChipsEl.classList.remove('is-hidden');
    });
    this.semanticInput.addEventListener('blur', () => {
      setTimeout(() => {
        if (document.activeElement !== this.semanticInput) {
          this.semanticChipsEl.classList.add('is-hidden');
        }
      }, 120);
    });
    this.renderSemanticChips();

    // Render Engine & Denoiser
    const modeSeg = el('div', 'segmented');
    modeSeg.style.width = '100%';
    const modes: Array<{ id: RenderParams['renderMode']; label: string }> = [
      { id: 'pathtrace', label: 'Path Trace' },
      { id: 'dvr', label: 'DVR' },
      { id: 'mip', label: 'MIP' },
    ];
    for (const m of modes) {
      const btn = el('button', 'segmented__item', m.label);
      btn.type = 'button';
      btn.addEventListener('click', () => {
        this.callbacks.onParamsChange({ renderMode: m.id });
      });
      modeSeg.appendChild(btn);
      this.renderModeBtns.set(m.id, btn);
    }
    advBody.appendChild(modeSeg);

    const denoiserRow = el('div', 'field__row');
    denoiserRow.appendChild(el('span', 'field__name', 'SVGF denoiser'));
    this.denoiserSwitch = this.createSwitch(this.params.denoiserEnabled, (checked) => {
      this.callbacks.onParamsChange({ denoiserEnabled: checked });
    });
    denoiserRow.appendChild(this.denoiserSwitch);
    advBody.appendChild(denoiserRow);

    this.densitySlider = this.createSlider(
      'Density',
      0.01,
      0.3,
      0.005,
      this.params.densityScale,
      (v) => v.toFixed(3),
      (v) => this.callbacks.onParamsChange({ densityScale: v }),
    );
    advBody.appendChild(this.densitySlider.input.closest('.field')!);

    this.exposureSlider = this.createSlider(
      'Exposure',
      0.2,
      3.0,
      0.05,
      this.params.exposure,
      (v) => v.toFixed(2),
      (v) => this.callbacks.onParamsChange({ exposure: v }),
    );
    advBody.appendChild(this.exposureSlider.input.closest('.field')!);

    this.brdfSlider = this.createSlider(
      'Surface shading',
      0,
      1,
      0.02,
      this.params.brdfWeight,
      (v) => `${Math.round(v * 100)}%`,
      (v) => this.callbacks.onParamsChange({ brdfWeight: v }),
    );
    advBody.appendChild(this.brdfSlider.input.closest('.field')!);

    this.lightAzimuthSlider = this.createSlider(
      'Light angle',
      -180,
      180,
      1,
      this.params.lightAzimuthDeg,
      (v) => `${Math.round(v)}°`,
      (v) => this.callbacks.onParamsChange({ lightAzimuthDeg: v }),
    );
    advBody.appendChild(this.lightAzimuthSlider.input.closest('.field')!);

    // MPR Slab
    const blendSeg = el('div', 'segmented');
    blendSeg.style.width = '100%';
    const blendModes: Array<{ id: RenderParams['mprBlendMode']; label: string }> = [
      { id: 'slice', label: 'Slice' },
      { id: 'mip', label: 'MIP' },
      { id: 'minip', label: 'MinIP' },
    ];
    for (const bm of blendModes) {
      const btn = el('button', 'segmented__item', bm.label);
      btn.type = 'button';
      btn.addEventListener('click', () => {
        this.callbacks.onParamsChange({ mprBlendMode: bm.id });
      });
      blendSeg.appendChild(btn);
      this.mprBlendBtns.set(bm.id, btn);
    }
    advBody.appendChild(blendSeg);

    this.mprSlabSlider = this.createSlider(
      'Slab thickness',
      0,
      30,
      0.5,
      this.params.mprSlabMm,
      (v) => `${v.toFixed(1)} mm`,
      (v) => this.callbacks.onParamsChange({ mprSlabMm: v }),
    );
    advBody.appendChild(this.mprSlabSlider.input.closest('.field')!);

    // Clip Box
    this.clipXSlider = this.createSlider(
      'Clip X',
      0.05,
      1,
      0.01,
      this.params.clipBox.max[0],
      (v) => `${Math.round(v * 100)}%`,
      (v) =>
        this.callbacks.onParamsChange({
          clipBox: {
            min: [...this.params.clipBox.min] as [number, number, number],
            max: [v, this.params.clipBox.max[1], this.params.clipBox.max[2]],
          },
        }),
    );
    advBody.appendChild(this.clipXSlider.input.closest('.field')!);

    this.clipYSlider = this.createSlider(
      'Clip Y',
      0.05,
      1,
      0.01,
      this.params.clipBox.max[1],
      (v) => `${Math.round(v * 100)}%`,
      (v) =>
        this.callbacks.onParamsChange({
          clipBox: {
            min: [...this.params.clipBox.min] as [number, number, number],
            max: [this.params.clipBox.max[0], v, this.params.clipBox.max[2]],
          },
        }),
    );
    advBody.appendChild(this.clipYSlider.input.closest('.field')!);

    this.clipZSlider = this.createSlider(
      'Clip Z',
      0.05,
      1,
      0.01,
      this.params.clipBox.max[2],
      (v) => `${Math.round(v * 100)}%`,
      (v) =>
        this.callbacks.onParamsChange({
          clipBox: {
            min: [...this.params.clipBox.min] as [number, number, number],
            max: [this.params.clipBox.max[0], this.params.clipBox.max[1], v],
          },
        }),
    );
    advBody.appendChild(this.clipZSlider.input.closest('.field')!);

    // Soft Posteriors, Tissue Wand & 3D Hessian Boost
    const softRow = el('div', 'field__row');
    softRow.appendChild(el('span', 'field__name', 'Soft tissue posteriors'));
    this.softPosteriorsSwitch = this.createSwitch(this.params.softPosteriorsEnabled, (checked) => {
      this.callbacks.onParamsChange({ softPosteriorsEnabled: checked });
    });
    softRow.appendChild(this.softPosteriorsSwitch);
    advBody.appendChild(softRow);
    this.softPosteriorsBadgeEl = el('div', 'meta-note', 'Run Anatomy AI to enable soft posteriors');
    advBody.appendChild(this.softPosteriorsBadgeEl);

    for (let i = 0; i < 4; i++) {
      const idx = i;
      const slider = this.createSlider(
        CT_SOFT_SPECTRUM_LABELS[idx],
        0,
        1,
        0.01,
        this.params.softPosteriorWeights[idx],
        (v) => `${Math.round(v * 100)}%`,
        (v) => {
          const next: Vec4 = [
            this.params.softPosteriorWeights[0],
            this.params.softPosteriorWeights[1],
            this.params.softPosteriorWeights[2],
            this.params.softPosteriorWeights[3],
          ];
          next[idx] = v;
          this.callbacks.onParamsChange({
            softPosteriorsEnabled: true,
            softPosteriorWeights: next,
          });
        },
      );
      this.softWeightSliders.push(slider);
      advBody.appendChild(slider.input.closest('.field')!);
    }

    const wandRow = el('div', 'field__row');
    wandRow.appendChild(el('span', 'field__name', 'Tissue wand (pick MPR)'));
    this.wandFeatBadgeEl = el('span', 'is-hidden', 'Hessian 8-D');
    this.wandSwitch = this.createSwitch(this.params.wand.enabled, (checked) => {
      this.callbacks.onParamsChange({
        wand: { ...this.params.wand, enabled: checked },
      });
    });
    wandRow.appendChild(this.wandSwitch);
    advBody.appendChild(wandRow);

    const wandBar = el('div', 'wand-bar');
    wandBar.appendChild(el('span', 'meta-note', 'Click to include · Alt+click to exclude'));
    const clearWandBtn = el('button', 'btn btn--micro', 'Clear');
    clearWandBtn.type = 'button';
    clearWandBtn.addEventListener('click', () => this.callbacks.onClearWand());
    wandBar.appendChild(clearWandBtn);
    advBody.appendChild(wandBar);

    this.wandStatusEl = el('div', 'wand-status is-hidden', 'Positive set');
    advBody.appendChild(this.wandStatusEl);

    this.wandSpecificitySlider = this.createSlider(
      'Wand specificity',
      0.05,
      0.95,
      0.01,
      this.params.wand.specificity,
      (v) => `${Math.round(v * 100)}%`,
      (v) =>
        this.callbacks.onParamsChange({
          wand: { ...this.params.wand, specificity: v },
        }),
    );
    advBody.appendChild(this.wandSpecificitySlider.input.closest('.field')!);

    const wandGlassRow = el('div', 'field__row');
    wandGlassRow.appendChild(el('span', 'field__name', 'Wand glass context'));
    this.wandGlassSwitch = this.createSwitch(this.params.wand.glassContext, (checked) => {
      this.callbacks.onParamsChange({
        wand: { ...this.params.wand, glassContext: checked },
      });
    });
    wandGlassRow.appendChild(this.wandGlassSwitch);
    advBody.appendChild(wandGlassRow);

    // 3D Hessian Geometry Boost
    const geomChips = el('div', 'preset-grid');
    const geomChipDefs: Array<{
      key: 'vesselness' | 'sheetness' | 'blobness' | 'edgeGlass';
      label: string;
      defaultOn: number;
    }> = [
      { key: 'vesselness', label: 'Vessels', defaultOn: 0.85 },
      { key: 'sheetness', label: 'Sheets', defaultOn: 0.8 },
      { key: 'blobness', label: 'Nodules', defaultOn: 0.85 },
      { key: 'edgeGlass', label: 'Edges', defaultOn: 0.75 },
    ];
    for (const def of geomChipDefs) {
      const btn = el('button', 'preset-btn', def.label);
      btn.type = 'button';
      btn.addEventListener('click', () => {
        const cur = this.params.geometryBoost[def.key];
        this.callbacks.onParamsChange({
          geometryBoost: {
            ...this.params.geometryBoost,
            [def.key]: cur > 0.05 ? 0 : def.defaultOn,
          },
        });
      });
      geomChips.appendChild(btn);
      this.geomChipBtns.set(def.key, btn);
    }
    advBody.appendChild(geomChips);

    this.geomVesselSlider = this.createSlider(
      'Vesselness',
      0,
      1,
      0.01,
      this.params.geometryBoost.vesselness,
      (v) => `${Math.round(v * 100)}%`,
      (v) =>
        this.callbacks.onParamsChange({
          geometryBoost: { ...this.params.geometryBoost, vesselness: v },
        }),
    );
    advBody.appendChild(this.geomVesselSlider.input.closest('.field')!);

    this.geomSheetSlider = this.createSlider(
      'Sheetness',
      0,
      1,
      0.01,
      this.params.geometryBoost.sheetness,
      (v) => `${Math.round(v * 100)}%`,
      (v) =>
        this.callbacks.onParamsChange({
          geometryBoost: { ...this.params.geometryBoost, sheetness: v },
        }),
    );
    advBody.appendChild(this.geomSheetSlider.input.closest('.field')!);

    this.geomBlobSlider = this.createSlider(
      'Blobness',
      0,
      1,
      0.01,
      this.params.geometryBoost.blobness,
      (v) => `${Math.round(v * 100)}%`,
      (v) =>
        this.callbacks.onParamsChange({
          geometryBoost: { ...this.params.geometryBoost, blobness: v },
        }),
    );
    advBody.appendChild(this.geomBlobSlider.input.closest('.field')!);

    this.geomEdgeGlassSlider = this.createSlider(
      'Edge glass',
      0,
      1,
      0.01,
      this.params.geometryBoost.edgeGlass,
      (v) => `${Math.round(v * 100)}%`,
      (v) =>
        this.callbacks.onParamsChange({
          geometryBoost: { ...this.params.geometryBoost, edgeGlass: v },
        }),
    );
    advBody.appendChild(this.geomEdgeGlassSlider.input.closest('.field')!);

    this.advancedDetailsEl.appendChild(advBody);
    advSection.appendChild(this.advancedDetailsEl);
    viewPanel.appendChild(advSection);

    this.tabPanels.set('view', viewPanel);
    railBody.appendChild(viewPanel);

    // Tab 2: Analysis (Verified Case Metadata, 1-Click Seed Lesion + RECIST, (       Structures/PET Fusion & Client-Side Anatomy AI))
    const analysisPanel = el('div', 'inspector-panel is-hidden');
    analysisPanel.setAttribute('role', 'tabpanel');

    // 1. Verified Case Summary (strictly unmodified TCIA / GDC metadata)
    this.caseMetaSectionEl = el('section', 'inspector__section is-hidden');
    const metaHeader = el('div', 'inspector__label');
    metaHeader.appendChild(el('span', undefined, 'Case Summary'));
    this.caseMetaSourceEl = el('span', 'meta-source');
    metaHeader.appendChild(this.caseMetaSourceEl);
    this.caseMetaSectionEl.appendChild(metaHeader);
    this.caseMetaGridEl = el('dl', 'case-meta-grid');
    this.caseMetaSectionEl.appendChild(this.caseMetaGridEl);
    analysisPanel.appendChild(this.caseMetaSectionEl);

    // 2. Lesion Measurement & 1-Click Interactive Seed
    const lesionSection = el('section', 'inspector__section');
    lesionSection.appendChild(el('div', 'inspector__label', 'Lesion Measurement'));

    const lesionActions = el('div', 'path-actions');
    this.seedLesionBtn = el('button', 'btn btn--accent path-btn-primary', 'Seed Lesion');
    this.seedLesionBtn.type = 'button';
    this.seedLesionBtn.title = 'Click inside a lesion on any 2D MPR slice for instant (<60 ms) 3D isolation and RECIST 1.1';
    this.seedLesionBtn.setAttribute('aria-pressed', 'false');
    this.seedLesionBtn.addEventListener('click', () => {
      const next = !(this.seedModeActive && !this.seedUseSam);
      this.setSeedMode(next, false);
      this.callbacks.onToggleSeedMode(next, false);
    });
    lesionActions.appendChild(this.seedLesionBtn);

    this.samLesionBtn = el('button', 'btn path-btn-secondary', 'SlimSAM AI');
    this.samLesionBtn.type = 'button';
    this.samLesionBtn.title = 'Click inside a lesion on an Axial slice to segment with local 13 MB SlimSAM-77 ONNX';
    this.samLesionBtn.setAttribute('aria-pressed', 'false');
    this.samLesionBtn.addEventListener('click', () => {
      const next = !(this.seedModeActive && this.seedUseSam);
      this.setSeedMode(next, true);
      this.callbacks.onToggleSeedMode(next, true);
    });
    lesionActions.appendChild(this.samLesionBtn);

    this.pathFocusBtn = el('button', 'btn path-btn-secondary is-hidden', 'Cutaway');
    this.pathFocusBtn.type = 'button';
    this.pathFocusBtn.title = 'Toggle surgical Quad cutaway through lesion centroid';
    this.pathFocusBtn.addEventListener('click', () => {
      this.callbacks.onFocusPathologyTumor();
    });
    lesionActions.appendChild(this.pathFocusBtn);

    this.pathExpertBtn = el('button', 'btn path-btn-secondary is-hidden', 'Expert SEG');
    this.pathExpertBtn.type = 'button';
    this.pathExpertBtn.title = 'Switch to ground-truth clinical DICOM-SEG contours';
    this.pathExpertBtn.addEventListener('click', () => {
      this.callbacks.onRestoreExpertSeg();
    });
    lesionActions.appendChild(this.pathExpertBtn);
    lesionSection.appendChild(lesionActions);

    this.seedHintEl = el(
      'div',
      'meta-note is-hidden',
      'Click inside a lesion on Axial, Coronal, or Sagittal MPR to isolate it in 3D.',
    );
    lesionSection.appendChild(this.seedHintEl);

    this.pathSummaryEl = el('div', 'lesion-readout is-hidden');
    lesionSection.appendChild(this.pathSummaryEl);

    // Collapsible Experimental Candidate Screening from Clinical Note
    const noteDetails = el('details', 'disclosure');
    noteDetails.appendChild(
      el('summary', 'disclosure__summary', 'Screen from clinical note (Experimental)'),
    );
    const noteBody = el('div', 'disclosure__body');
    this.pathSourceEl = el('span', 'is-hidden', '');
    this.pathTextarea = el('textarea', 'path-textarea');
    this.pathTextarea.rows = 3;
    this.pathTextarea.spellcheck = false;
    this.pathTextarea.placeholder =
      'Enter clinical or radiology note (e.g. "Right upper lobe lung mass, 5 cm")...';
    this.pathTextarea.setAttribute('aria-label', 'Clinical screening note');
    this.pathTextarea.addEventListener('input', () => {
      this.renderPathologyChips(this.pathTextarea.value);
    });
    noteBody.appendChild(this.pathTextarea);

    this.pathChipsEl = el('div', 'path-chips is-hidden');
    noteBody.appendChild(this.pathChipsEl);

    this.pathIsolateBtn = el('button', 'btn', 'Run Candidate Screening');
    this.pathIsolateBtn.type = 'button';
    this.pathIsolateBtn.style.width = '100%';
    this.pathIsolateBtn.addEventListener('click', () => {
      this.callbacks.onRunPathologyIsolation(this.pathTextarea.value);
    });
    noteBody.appendChild(this.pathIsolateBtn);
    noteDetails.appendChild(noteBody);
    lesionSection.appendChild(noteDetails);

    // Collapsible Opt-In BYOK AI Slice Scout (Local Ollama / NVIDIA NIM / Custom)
    const vlmDetails = el('details', 'disclosure');
    vlmDetails.appendChild(el('summary', 'disclosure__summary', 'AI Slice Scout (Local / NIM)'));
    const vlmBody = el('div', 'disclosure__body');

    const providerSelect = el('select', 'select');
    providerSelect.setAttribute('aria-label', 'AI Scout provider');
    for (const preset of VLM_PROVIDER_PRESETS) {
      const opt = el('option', undefined, preset.label);
      opt.value = preset.id;
      providerSelect.appendChild(opt);
    }
    vlmBody.appendChild(providerSelect);

    const endpointInput = el('input', 'num-input');
    endpointInput.type = 'url';
    endpointInput.placeholder = 'Endpoint URL (https:// or http://localhost:11434/...)';
    endpointInput.value = VLM_PROVIDER_PRESETS[0].endpointUrl;
    endpointInput.setAttribute('aria-label', 'AI endpoint URL');
    vlmBody.appendChild(endpointInput);

    const modelInput = el('input', 'num-input');
    modelInput.type = 'text';
    modelInput.placeholder = 'Model (e.g. medgemma or meta/llama-3.2-90b-vision-instruct)';
    modelInput.value = VLM_PROVIDER_PRESETS[0].defaultModel;
    modelInput.setAttribute('aria-label', 'AI model name');
    vlmBody.appendChild(modelInput);

    const apiKeyInput = el('input', 'num-input is-hidden');
    apiKeyInput.type = 'password';
    apiKeyInput.placeholder = 'API key / NIM token (kept in session only)';
    apiKeyInput.autocomplete = 'off';
    apiKeyInput.setAttribute('aria-label', 'API key');
    try {
      const savedKey = sessionStorage.getItem('kinesis_byok_key');
      if (savedKey) apiKeyInput.value = savedKey;
    } catch {
      // Ignore storage access restrictions
    }
    apiKeyInput.addEventListener('input', () => {
      try {
        if (apiKeyInput.value.trim()) {
          sessionStorage.setItem('kinesis_byok_key', apiKeyInput.value.trim());
        } else {
          sessionStorage.removeItem('kinesis_byok_key');
        }
      } catch {
        // Ignore storage restrictions
      }
    });
    vlmBody.appendChild(apiKeyInput);

    const confirmWrap = el('label', 'vlm-confirm is-hidden');
    const confirmCheck = el('input');
    confirmCheck.type = 'checkbox';
    confirmWrap.appendChild(confirmCheck);
    confirmWrap.appendChild(
      el('span', undefined, 'Confirm anonymized scan before sending 16-slice contact sheet'),
    );
    vlmBody.appendChild(confirmWrap);

    const syncVlmEndpointUi = (): void => {
      const isLocal = isLocalEndpointUrl(endpointInput.value);
      const pid = providerSelect.value;
      apiKeyInput.classList.toggle('is-hidden', isLocal && pid !== 'custom');
      confirmWrap.classList.toggle('is-hidden', isLocal);
    };

    providerSelect.addEventListener('change', () => {
      const found = VLM_PROVIDER_PRESETS.find((p) => p.id === providerSelect.value);
      if (found) {
        if (found.endpointUrl) endpointInput.value = found.endpointUrl;
        if (found.defaultModel) modelInput.value = found.defaultModel;
      }
      confirmCheck.checked = false;
      syncVlmEndpointUi();
    });
    endpointInput.addEventListener('input', syncVlmEndpointUi);
    syncVlmEndpointUi();

    this.vlmRunBtn = el('button', 'btn', 'Scout Slices & Isolate');
    this.vlmRunBtn.type = 'button';
    this.vlmRunBtn.style.width = '100%';
    this.vlmRunBtn.addEventListener('click', () => {
      this.callbacks.onRunVlmScout({
        endpointUrl: endpointInput.value.trim(),
        model: modelInput.value.trim(),
        apiKey: apiKeyInput.value.trim() || undefined,
        clinicalNote: this.pathTextarea.value.trim() || undefined,
        anonymizationConfirmed: confirmCheck.checked,
      });
    });
    vlmBody.appendChild(this.vlmRunBtn);

    this.vlmStatusEl = el('div', 'meta-note is-hidden');
    vlmBody.appendChild(this.vlmStatusEl);

    vlmDetails.appendChild(vlmBody);
    lesionSection.appendChild(vlmDetails);
    analysisPanel.appendChild(lesionSection);

    // 3. PET Fusion Section (shown only when activePet !== null)
    this.petSectionEl = el('section', 'inspector__section is-hidden');
    const petLabelRow = el('div', 'inspector__label');
    petLabelRow.appendChild(el('span', undefined, 'PET Fusion (SUVbw)'));
    this.petSwitch = this.createSwitch(this.params.petEnabled, (checked) => {
      this.callbacks.onParamsChange({ petEnabled: checked });
    });
    petLabelRow.appendChild(this.petSwitch);
    this.petSectionEl.appendChild(petLabelRow);

    this.petOpacitySlider = this.createSlider(
      'Opacity',
      0,
      1,
      0.02,
      this.params.petOpacity,
      (v) => `${Math.round(v * 100)}%`,
      (v) => this.callbacks.onParamsChange({ petOpacity: v }),
    );
    this.petSectionEl.appendChild(this.petOpacitySlider.input.closest('.field')!);

    this.petSuvMinSlider = this.createSlider(
      'SUV min',
      0,
      10,
      0.1,
      this.params.petSuvMin,
      (v) => v.toFixed(1),
      (v) => this.callbacks.onParamsChange({ petSuvMin: v }),
    );
    this.petSectionEl.appendChild(this.petSuvMinSlider.input.closest('.field')!);

    this.petSuvMaxSlider = this.createSlider(
      'SUV max',
      1,
      30,
      0.5,
      this.params.petSuvMax,
      (v) => v.toFixed(1),
      (v) => this.callbacks.onParamsChange({ petSuvMax: v }),
    );
    this.petSectionEl.appendChild(this.petSuvMaxSlider.input.closest('.field')!);

    const qibaRow = el('div', 'qiba-row');
    const weightField = el('div', 'field');
    weightField.appendChild(el('span', 'field__name', 'Weight kg'));
    this.petWeightInput = this.createNumberInput('70', '0.5', '10', '300');
    weightField.appendChild(this.petWeightInput);

    const doseField = el('div', 'field');
    doseField.appendChild(el('span', 'field__name', 'Dose MBq'));
    this.petDoseInput = this.createNumberInput('370', '1', '1', '2000');
    doseField.appendChild(this.petDoseInput);

    const triggerRecalc = (): void => {
      const w = parseFloat(this.petWeightInput.value);
      const d = parseFloat(this.petDoseInput.value);
      if (Number.isFinite(w) && w > 0 && Number.isFinite(d) && d > 0) {
        this.callbacks.onRecalcPetSuv(w, d);
      }
    };
    this.petWeightInput.addEventListener('change', triggerRecalc);
    this.petDoseInput.addEventListener('change', triggerRecalc);

    const recalcBtn = el('button', 'btn', 'Recalc');
    recalcBtn.type = 'button';
    recalcBtn.title = 'Recalculate QIBA SUVbw calibration';
    recalcBtn.addEventListener('click', triggerRecalc);

    qibaRow.appendChild(weightField);
    qibaRow.appendChild(doseField);
    qibaRow.appendChild(recalcBtn);
    this.petSectionEl.appendChild(qibaRow);

    this.petWarningEl = el('div', 'error-banner is-hidden');
    this.petWarningEl.style.marginTop = '8px';
    this.petWarningEl.style.padding = '6px 8px';
    this.petWarningEl.style.fontSize = '11px';
    this.petSectionEl.appendChild(this.petWarningEl);
    analysisPanel.appendChild(this.petSectionEl);

    // 4. Structures & Lesions (shown when activeSeg !== null)
    this.segSectionEl = el('section', 'inspector__section is-hidden');
    const segLabelRow = el('div', 'inspector__label');
    segLabelRow.appendChild(el('span', undefined, 'Structures & Lesions'));
    this.segSwitch = this.createSwitch(this.params.segEnabled, (checked) => {
      this.callbacks.onParamsChange({ segEnabled: checked });
    });
    segLabelRow.appendChild(this.segSwitch);
    this.segSectionEl.appendChild(segLabelRow);

    const fusionMaskField = el('div', 'field');
    fusionMaskField.appendChild(this.createMaskModeControl(this.fusionMaskModeBtns));
    this.segSectionEl.appendChild(fusionMaskField);

    this.segListEl = el('div', 'seg-list');
    this.segSectionEl.appendChild(this.segListEl);
    analysisPanel.appendChild(this.segSectionEl);

    this.fusionEmptyEl = el('div', 'is-hidden');

    // 5. Client-Side Anatomy AI
    const autoSection = el('section', 'inspector__section');
    autoSection.appendChild(el('div', 'inspector__label', 'Anatomy AI'));

    this.autoBrainBtn = el('button', 'auto-anatomy-btn is-hidden');
    this.autoBrainBtn.type = 'button';
    this.autoBrainBtn.title = 'Run in-browser WebGPU MeshNet-18 brain parcellation';
    this.autoBrainBtn.appendChild(el('span', 'auto-anatomy-btn__dot'));
    this.autoBrainBtnText = el('span', 'auto-anatomy-btn__text', 'Brain Parcellation (18)');
    this.autoBrainBtn.appendChild(this.autoBrainBtnText);
    this.autoBrainBtn.addEventListener('click', () => {
      if (!this.autoAnatomyRunning) {
        this.callbacks.onRunAutoAnatomy('brain');
      }
    });
    autoSection.appendChild(this.autoBrainBtn);

    this.autoCtRowEl = el('div', 'auto-btn-row');
    this.autoCtFastBtn = el('button', 'auto-anatomy-btn auto-anatomy-btn--secondary');
    this.autoCtFastBtn.type = 'button';
    this.autoCtFastBtn.title = 'Fast CT compartment mask and table removal';
    this.autoCtFastBtnText = el('span', 'auto-anatomy-btn__text', 'Fast CT Mask');
    this.autoCtFastBtn.appendChild(this.autoCtFastBtnText);
    this.autoCtFastBtn.addEventListener('click', () => {
      if (!this.autoAnatomyRunning) {
        this.callbacks.onRunAutoAnatomy('ct-fast');
      }
    });

    this.autoCtDeepBtn = el('button', 'auto-anatomy-btn');
    this.autoCtDeepBtn.type = 'button';
    this.autoCtDeepBtn.title = 'TotalSegmentator 3 mm WebGPU ONNX multi-organ segmentation';
    this.autoCtDeepBtn.appendChild(el('span', 'auto-anatomy-btn__dot'));
    this.autoCtDeepBtnText = el('span', 'auto-anatomy-btn__text', 'CT Organs (104)');
    this.autoCtDeepBtn.appendChild(this.autoCtDeepBtnText);
    this.autoCtDeepBtn.addEventListener('click', () => {
      if (!this.autoAnatomyRunning) {
        this.callbacks.onRunAutoAnatomy('ct-deep');
      }
    });

    this.autoCtRowEl.appendChild(this.autoCtFastBtn);
    this.autoCtRowEl.appendChild(this.autoCtDeepBtn);
    autoSection.appendChild(this.autoCtRowEl);

    this.autoAnatomyReadyEl = el('div', 'auto-anatomy-ready is-hidden');
    this.autoSummaryEl = el('div', 'meta-note is-hidden');
    this.autoAnatomyReadyEl.appendChild(this.autoSummaryEl);
    this.autoAnatomyReadyEl.appendChild(this.createMaskModeControl(this.layersMaskModeBtns));
    this.smartPresetsEl = el('div', 'preset-grid');
    this.autoAnatomyReadyEl.appendChild(this.smartPresetsEl);
    autoSection.appendChild(this.autoAnatomyReadyEl);
    analysisPanel.appendChild(autoSection);

    this.tabPanels.set('analysis', analysisPanel);
    railBody.appendChild(analysisPanel);

    rail.appendChild(railBody);
    this.shellEl.appendChild(rail);

    // Quiet 24px Bottom Readout Bar (GPU diagnostics hidden by default)
    const telemetry = el('footer', 'telemetry');

    const telLeft = el('div', 'telemetry__left');
    this.telHintEl = el(
      'span',
      'telemetry__hint',
      'Drag to orbit · Scroll to slice · Right-drag W/L · Space cutaway',
    );
    this.telProbeEl = el('span', 'telemetry__probe is-hidden');
    telLeft.appendChild(this.telHintEl);
    telLeft.appendChild(this.telProbeEl);
    telemetry.appendChild(telLeft);

    this.telRightEl = el('div', 'telemetry__right is-hidden', '');
    telemetry.appendChild(this.telRightEl);

    this.shellEl.appendChild(telemetry);

    // Window-Wide Drag & Drop Overlay
    this.dropOverlayEl = el('div', 'drop-overlay');
    const frame = el('div', 'drop-overlay__frame');
    const frameInner = el('div');
    frameInner.appendChild(el('div', 'drop-overlay__title', 'Drop DICOM Folder or ZIP Archive'));
    frameInner.appendChild(
      el('div', 'drop-overlay__hint', 'CT, PET, MR, and SEG series align automatically in LPS space.'),
    );
    frameInner.appendChild(el('div', 'drop-overlay__formats', 'DICOM · ZIP · MULTI-SERIES'));
    frame.appendChild(frameInner);
    this.dropOverlayEl.appendChild(frame);
    this.shellEl.appendChild(this.dropOverlayEl);

    // Fixed Error Banner
    this.errorBannerEl = el('div', 'error-banner error-banner--fixed is-hidden');
    this.errorBannerEl.setAttribute('role', 'alert');
    this.errorBannerEl.appendChild(el('span', 'error-banner__icon', '!'));
    const errBody = el('div', 'error-banner__body');
    errBody.appendChild(el('div', 'error-banner__title', 'Workstation Notice'));
    this.errorDetailEl = el('div', 'error-banner__detail');
    errBody.appendChild(this.errorDetailEl);
    this.errorBannerEl.appendChild(errBody);
    const dismissBtn = el('button', 'error-banner__dismiss', '×');
    dismissBtn.type = 'button';
    dismissBtn.setAttribute('aria-label', 'Dismiss error');
    dismissBtn.addEventListener('click', () => this.setError(null));
    this.errorBannerEl.appendChild(dismissBtn);
    this.shellEl.appendChild(this.errorBannerEl);

    this.toastEl = el('div', 'toast is-hidden');
    this.toastEl.setAttribute('role', 'status');
    this.toastEl.setAttribute('aria-live', 'polite');
    this.shellEl.appendChild(this.toastEl);

    // Bind global interactions
    this.bindDragAndDrop();
    this.bindKeyboardShortcuts();

    // Sync initial UI state
    this.updateParams(this.params);
  }

  getLayout(): LayoutMode {
    return this.layout;
  }

  getCanvases(): {
    volume3d: HTMLCanvasElement;
    axial: HTMLCanvasElement;
    coronal: HTMLCanvasElement;
    sagittal: HTMLCanvasElement;
  } {
    return {
      volume3d: this.canvas3d,
      axial: this.canvasAxial,
      coronal: this.canvasCoronal,
      sagittal: this.canvasSagittal,
    };
  }

  updateStudies(
    studies: StudyCollection[],
    activeCt: VolumeData | null,
    activePet: VolumeData | null,
    activeSeg: VolumeData | null,
  ): void {
    // Update unified topbar Study & Case Pill
    if (activeCt) {
      const parentStudy = studies.find((s) => s.volumes.some((v) => v.id === activeCt.id)) ?? studies[0];
      const title =
        parentStudy?.patientName ||
        parentStudy?.studyDescription ||
        activeCt.label ||
        'Loaded Study';
      this.rawStudyTitle = title;
      this.studyPillNameEl.textContent = this.hidePhi ? 'ANONYMIZED' : title;
      this.studyPillModEl.textContent = activeCt.modality;
      this.studyPillSepEl.classList.remove('is-hidden');
      this.studyPillModEl.classList.remove('is-hidden');
    } else {
      this.rawStudyTitle = 'Select Case';
      this.studyPillNameEl.textContent = 'Select Case';
      this.studyPillModEl.textContent = 'DICOM';
      this.studyPillSepEl.classList.remove('is-hidden');
      this.studyPillModEl.classList.remove('is-hidden');
    }

    // Update Loaded Series strip inside Case Sheet (only when >1 volume exists)
    const allVolumes: Array<{ vol: VolumeData; studyLabel: string }> = [];
    for (const study of studies) {
      const studyLabel = study.patientName || study.studyDescription || 'Study';
      for (const vol of study.volumes) {
        allVolumes.push({ vol, studyLabel });
      }
    }

    this.loadedSeriesListEl.innerHTML = '';
    if (allVolumes.length > 1) {
      this.loadedSeriesSectionEl.classList.remove('is-hidden');
      for (const { vol } of allVolumes) {
        const chip = el('button', 'series-chip');
        chip.type = 'button';
        const isActive = activeCt !== null && vol.id === activeCt.id;
        if (isActive) chip.classList.add('is-active');
        chip.title = `[${vol.modality}] ${vol.label}`;
        chip.appendChild(el('span', 'series-chip__mod', vol.modality));
        chip.appendChild(el('span', 'series-chip__label', vol.label));
        chip.addEventListener('click', () => {
          this.setCaseSheetOpen(false);
          this.callbacks.onSelectVolume(vol.id);
        });
        this.loadedSeriesListEl.appendChild(chip);
      }
    } else {
      this.loadedSeriesSectionEl.classList.add('is-hidden');
    }

    // Update modality-adaptive Layers UI, Spectra labels & TF histogram
    this.activeCtScalars = activeCt ? activeCt.scalars : null;
    this.activeCtModality = activeCt ? activeCt.modality : 'CT';
    this.hasActivePet = activePet !== null;
    this.activeCtRobustRange = activeCt
      ? activeCt.modality === 'CT'
        ? [-1024, 2048]
        : computeRobustScalarRange(activeCt.scalars, activeCt.scalarMin, activeCt.scalarMax)
      : [-1024, 2048];

    this.mprWindowSectionEl.classList.toggle('is-hidden', this.activeCtModality !== 'CT');
    this.renderTissueChips(this.activeCtModality);
    this.renderSemanticChips();
    this.updateAutoAnatomyButtonsForModality();
    this.updateSoftSpectrumLabels();

    const effective = resolveEffectivePreset(
      getPresetById(this.params.presetId),
      this.activeCtModality,
      this.activeCtRobustRange[0],
      this.activeCtRobustRange[1],
      this.params.customTfPoints,
      this.params.tfThresholdShift,
      this.params.tfOpacityGain,
    );
    this.tfWidget.setData(this.activeCtScalars, effective);

    // Dynamic Fusion Tab (PET + SEG)
    const hasPet = activePet !== null;
    const hasSeg = activeSeg !== null;

    this.fusionDotEl.classList.toggle('is-hidden', !hasPet && !hasSeg);
    this.petSectionEl.classList.toggle('is-hidden', !hasPet);
    this.segSectionEl.classList.toggle('is-hidden', !hasSeg);
    this.fusionEmptyEl.classList.toggle('is-hidden', hasPet || hasSeg);

    if (activePet?.petCalibration) {
      const cal = activePet.petCalibration;
      this.petWeightInput.value = cal.patientWeightKg.toFixed(1);
      this.petDoseInput.value = cal.injectedDoseMBq.toFixed(1);
      if (cal.warning) {
        this.petWarningEl.textContent = cal.warning;
        this.petWarningEl.classList.remove('is-hidden');
      } else {
        this.petWarningEl.classList.add('is-hidden');
      }
    } else {
      this.petWarningEl.classList.add('is-hidden');
    }

    this.activeSegLabels = activeSeg?.segmentLabels;
    this.activeSegMetrics = activeSeg
      ? computeSegmentVolumetrics(activeSeg, activeCt, activePet)
      : new Map();
    this.renderSegmentList();
  }

  updateParams(params: RenderParams): void {
    this.params = {
      ...params,
      segMaskMode: params.segMaskMode ?? 'overlay',
      segOrganOpacity: { ...(params.segOrganOpacity ?? {}) },
      segVisibility: { ...(params.segVisibility ?? {}) },
      clipBox: {
        min: [...params.clipBox.min] as [number, number, number],
        max: [...params.clipBox.max] as [number, number, number],
      },
      mprCrosshairUvw: [...params.mprCrosshairUvw] as [number, number, number],
    };

    // Cutaway controls
    for (const [mode, btn] of this.cutawayBtns) {
      const active = mode === params.cutawayMode;
      btn.setAttribute('aria-pressed', String(active));
      btn.classList.toggle('is-active', active);
    }
    this.cutFaceSwitch.setAttribute('aria-checked', String(params.cutPlaneShading));

    // Clinical Axial WL/WW readout
    this.axialWlBadgeEl.textContent = `W ${Math.round(params.mprWindowWidth)} · L ${Math.round(params.mprWindowCenter)}`;

    // Render mode
    for (const [mode, btn] of this.renderModeBtns) {
      const active = mode === params.renderMode;
      btn.setAttribute('aria-pressed', String(active));
      btn.classList.toggle('is-active', active);
    }
    this.modeBadgeEl.textContent = this.formatRenderMode(params.renderMode);

    // Switches
    this.denoiserSwitch.setAttribute('aria-checked', String(params.denoiserEnabled));
    this.petSwitch.setAttribute('aria-checked', String(params.petEnabled));
    this.segSwitch.setAttribute('aria-checked', String(params.segEnabled));
    this.softPosteriorsSwitch.setAttribute('aria-checked', String(params.softPosteriorsEnabled));
    this.wandSwitch.setAttribute('aria-checked', String(params.wand.enabled));
    this.wandGlassSwitch.setAttribute('aria-checked', String(params.wand.glassContext));

    // Soft Posteriors sliders
    for (let i = 0; i < 4; i++) {
      this.setSliderValue(this.softWeightSliders[i], params.softPosteriorWeights[i] ?? 1);
    }

    // Tissue Wand status & specificity
    this.setSliderValue(this.wandSpecificitySlider, params.wand.specificity);
    if (params.wand.hasPositive && params.wand.hasNegative) {
      this.wandStatusEl.textContent = '+ & - set';
      this.wandStatusEl.classList.remove('is-hidden');
    } else if (params.wand.hasPositive) {
      this.wandStatusEl.textContent = 'Positive set';
      this.wandStatusEl.classList.remove('is-hidden');
    } else if (params.wand.hasNegative) {
      this.wandStatusEl.textContent = 'Negative set';
      this.wandStatusEl.classList.remove('is-hidden');
    } else {
      this.wandStatusEl.classList.add('is-hidden');
    }

    // 3D Geometry Spectra sliders & toggle chips
    this.setSliderValue(this.geomVesselSlider, params.geometryBoost.vesselness);
    this.setSliderValue(this.geomSheetSlider, params.geometryBoost.sheetness);
    this.setSliderValue(this.geomBlobSlider, params.geometryBoost.blobness);
    this.setSliderValue(this.geomEdgeGlassSlider, params.geometryBoost.edgeGlass);
    for (const [key, btn] of this.geomChipBtns) {
      const active = params.geometryBoost[key] > 0.05;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    // Mask mode controls (Layers + Fusion)
    const activeMaskMode: SegMaskMode = this.params.segMaskMode;
    for (const map of [this.layersMaskModeBtns, this.fusionMaskModeBtns]) {
      for (const [mode, btn] of map) {
        const active = mode === activeMaskMode;
        btn.setAttribute('aria-pressed', String(active));
        btn.classList.toggle('is-active', active);
      }
    }

    // Preset, tissue chips & TF widget
    this.presetSelect.value = params.presetId;
    for (const [presetId, btn] of this.tissueChipBtns) {
      const active = presetId === params.presetId;
      btn.setAttribute('aria-pressed', String(active));
      btn.classList.toggle('is-active', active);
    }

    const effectivePreset = resolveEffectivePreset(
      getPresetById(params.presetId),
      this.activeCtModality,
      this.activeCtRobustRange[0],
      this.activeCtRobustRange[1],
      params.customTfPoints,
      params.tfThresholdShift,
      params.tfOpacityGain,
    );
    this.tfWidget.setData(this.activeCtScalars, effectivePreset);

    // Sliders
    this.setSliderValue(this.tfThresholdSlider, params.tfThresholdShift);
    this.setSliderValue(this.tfOpacityGainSlider, params.tfOpacityGain);
    this.setSliderValue(this.densitySlider, params.densityScale);
    this.setSliderValue(this.exposureSlider, params.exposure);
    this.setSliderValue(this.brdfSlider, params.brdfWeight);
    this.setSliderValue(this.lightAzimuthSlider, params.lightAzimuthDeg);
    this.setSliderValue(this.petOpacitySlider, params.petOpacity);
    this.setSliderValue(this.petSuvMinSlider, params.petSuvMin);
    this.setSliderValue(this.petSuvMaxSlider, params.petSuvMax);
    this.setSliderValue(this.clipXSlider, params.clipBox.max[0]);
    this.setSliderValue(this.clipYSlider, params.clipBox.max[1]);
    this.setSliderValue(this.clipZSlider, params.clipBox.max[2]);
    this.setSliderValue(this.mprSlabSlider, params.mprSlabMm);

    // Segment rows visibility & opacity sync (in-place to preserve active slider drags)
    this.syncSegmentRows();

    // MPR window presets
    for (const wp of this.mprWindowBtns) {
      const active =
        Math.abs(params.mprWindowCenter - wp.center) < 1 &&
        Math.abs(params.mprWindowWidth - wp.width) < 1;
      wp.btn.setAttribute('aria-pressed', String(active));
    }

    // MPR blend mode
    for (const [mode, btn] of this.mprBlendBtns) {
      const active = mode === params.mprBlendMode;
      btn.setAttribute('aria-pressed', String(active));
      btn.classList.toggle('is-active', active);
    }

    // Sync mobile slice scrubber
    if (document.activeElement !== this.mobileSliceScrubber) {
      const axis = this.getPlaneAxis(this.activeMobilePlane);
      this.mobileSliceScrubber.value = String(params.mprCrosshairUvw[axis]);
      updateRangeFill(this.mobileSliceScrubber);
    }
  }

  updateTelemetry(
    telemetry: FrameTelemetry,
    sliceIndices?: {
      axial: [number, number];
      coronal: [number, number];
      sagittal: [number, number];
    },
  ): void {
    // Left side: live cursor probe when hovering a slice, else keyboard shortcut hint
    if (telemetry.cursorWorldMm) {
      const [x, y, z] = telemetry.cursorWorldMm;
      const items: Array<{ prefix: string; value: string; accent?: boolean }> = [
        { prefix: 'LPS ', value: `${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)} mm` },
      ];
      if (telemetry.cursorHu !== null) {
        const unit = this.activeCtModality === 'CT' ? 'HU' : 'SI';
        items.push({ prefix: `${unit} `, value: String(Math.round(telemetry.cursorHu)), accent: true });
      }
      if (telemetry.cursorSuv !== null) {
        items.push({ prefix: 'SUV ', value: telemetry.cursorSuv.toFixed(2) });
      }
      if (telemetry.cursorSegLabel) {
        items.push({ prefix: 'Region ', value: telemetry.cursorSegLabel });
      }
      this.telProbeEl.textContent = '';
      items.forEach((item, idx) => {
        if (idx > 0) {
          this.telProbeEl.appendChild(el('span', 'telemetry__dot', '·'));
        }
        this.telProbeEl.appendChild(document.createTextNode(item.prefix));
        const b = document.createElement('b');
        if (item.accent) b.className = 'is-accent';
        b.textContent = item.value;
        this.telProbeEl.appendChild(b);
      });
      this.telHintEl.classList.add('is-hidden');
      this.telProbeEl.classList.remove('is-hidden');
    } else {
      this.telProbeEl.classList.add('is-hidden');
      this.telHintEl.classList.remove('is-hidden');
    }

    // Right side: GPU diagnostics (hidden by default unless enabled in ··· menu)
    if (this.showGpuDiagnostics) {
      if (isMobileViewport()) {
        this.telRightEl.textContent = `${telemetry.sampleCount} spp · ${telemetry.fps.toFixed(0)} fps · ${telemetry.vramMB.toFixed(0)} MB`;
      } else {
        const gpu = telemetry.gpuBackend || 'WebGPU';
        this.telRightEl.textContent = `${telemetry.sampleCount} spp · ${telemetry.fps.toFixed(0)} fps · ${telemetry.vramMB.toFixed(0)} MB · ${telemetry.activeBricks}/${telemetry.totalBricks} bricks · ${gpu}`;
      }
      this.setBadgePair(this.sppBadgeEl, String(telemetry.sampleCount), ' spp');
    }

    if (sliceIndices) {
      this.setBadgePair(this.sliceBadges.axial, String(sliceIndices.axial[0]), ` / ${sliceIndices.axial[1]}`);
      this.setBadgePair(this.sliceBadges.coronal, String(sliceIndices.coronal[0]), ` / ${sliceIndices.coronal[1]}`);
      this.setBadgePair(this.sliceBadges.sagittal, String(sliceIndices.sagittal[0]), ` / ${sliceIndices.sagittal[1]}`);
      const activeIdx = sliceIndices[this.activeMobilePlane];
      this.mobileSliceCounterEl.textContent = `${activeIdx[0]}/${activeIdx[1]}`;
      if (document.activeElement !== this.mobileSliceScrubber && activeIdx[1] > 1) {
        const norm = (activeIdx[0] - 1) / (activeIdx[1] - 1);
        this.mobileSliceScrubber.value = String(norm);
        updateRangeFill(this.mobileSliceScrubber);
      }
    }
  }

  setLoading(message: string | null, pct?: number): void {
    if (!message) {
      this.loadingStatusEl.classList.add('is-hidden');
      this.loadingBarEl.classList.add('is-hidden');
      this.loadingBarEl.classList.remove('is-indeterminate');
      return;
    }

    this.loadingStatusEl.textContent =
      pct !== undefined ? `${message} · ${Math.round(pct)}%` : message;
    this.loadingStatusEl.classList.remove('is-hidden');
    this.loadingBarEl.classList.remove('is-hidden');

    if (pct === undefined) {
      this.loadingBarEl.classList.add('is-indeterminate');
    } else {
      this.loadingBarEl.classList.remove('is-indeterminate');
      const norm = Math.max(0, Math.min(1, pct / 100));
      this.loadingBarEl.style.setProperty('--progress', String(norm));
    }
  }

  setError(message: string | null): void {
    if (!message) {
      this.errorBannerEl.classList.add('is-hidden');
      return;
    }
    this.errorDetailEl.textContent = message;
    this.errorBannerEl.classList.remove('is-hidden');
  }

  setHidePhi(hide: boolean): void {
    this.hidePhi = hide;
    this.hidePhiBtn.classList.toggle('is-active', hide);
    this.hidePhiBtn.setAttribute('aria-checked', String(hide));
    this.hidePhiBtn.textContent = hide ? '✓ Hide patient ID' : 'Hide patient ID';
    if (this.rawStudyTitle !== 'Select Case') {
      this.studyPillNameEl.textContent = hide ? 'ANONYMIZED' : this.rawStudyTitle;
    }
  }

  setGpuDiagnosticsVisible(visible: boolean): void {
    this.showGpuDiagnostics = visible;
    this.diagnosticsMenuBtn.classList.toggle('is-active', visible);
    this.diagnosticsMenuBtn.setAttribute('aria-checked', String(visible));
    this.diagnosticsMenuBtn.textContent = visible ? '✓ GPU diagnostics' : 'GPU diagnostics';
    this.telRightEl.classList.toggle('is-hidden', !visible);
    this.sppBadgeEl.classList.toggle('is-hidden', !visible);
  }

  setSeedMode(enabled: boolean, useSam = false): void {
    this.seedModeActive = enabled;
    this.seedUseSam = enabled ? useSam : false;
    this.seedLesionBtn.classList.toggle('is-active', enabled && !useSam);
    this.seedLesionBtn.setAttribute('aria-pressed', String(enabled && !useSam));
    this.seedLesionBtn.textContent = enabled && !useSam ? 'Click Slice...' : 'Seed Lesion';
    this.samLesionBtn.classList.toggle('is-active', enabled && useSam);
    this.samLesionBtn.setAttribute('aria-pressed', String(enabled && useSam));
    this.samLesionBtn.textContent = enabled && useSam ? 'Click Slice...' : 'SlimSAM AI';
    this.seedHintEl.textContent = useSam
      ? 'Click inside a lesion on the Axial MPR slice to run local SlimSAM-77 (13 MB ONNX) + 3D RECIST.'
      : 'Click inside a lesion on Axial, Coronal, or Sagittal MPR to isolate it in 3D.';
    this.seedHintEl.classList.toggle('is-hidden', !enabled);
  }

  setVlmScoutState(state: { running?: boolean; status?: string | null }): void {
    if (state.running !== undefined) {
      this.vlmRunBtn.disabled = state.running;
      this.vlmRunBtn.textContent = state.running ? 'Scouting 16 slices...' : 'Scout Slices & Isolate';
    }
    if (state.status !== undefined) {
      if (state.status) {
        this.vlmStatusEl.textContent = state.status;
        this.vlmStatusEl.classList.remove('is-hidden');
      } else {
        this.vlmStatusEl.textContent = '';
        this.vlmStatusEl.classList.add('is-hidden');
      }
    }
  }

  setCaseMetadata(rows: Array<{ label: string; value: string }>, sourceCitation?: string): void {
    this.caseMetaGridEl.textContent = '';
    if (!rows.length) {
      this.caseMetaSectionEl.classList.add('is-hidden');
      return;
    }
    this.caseMetaSourceEl.textContent = sourceCitation || '';
    for (const row of rows) {
      this.caseMetaGridEl.appendChild(el('dt', 'case-meta__k', row.label));
      this.caseMetaGridEl.appendChild(el('dd', 'case-meta__v', row.value));
    }
    this.caseMetaSectionEl.classList.remove('is-hidden');
  }

  /**
   * Update calibrated physical mm scale bar and optional RECIST 1.1 axial calipers
   * directly over the Axial MPR canvas using exact WebGPU projection geometry.
   */
  updateAxialOverlay(
    projection: AxialDisplayProjection | null,
    caliper: AxialRecistCaliper | null,
    currentAxialW: number,
  ): void {
    const scaleWrap = this.axialScaleBarEl.parentElement;
    if (!projection || projection.pixelsPerMm <= 0) {
      scaleWrap?.classList.add('is-hidden');
      this.axialCaliperSvg.textContent = '';
      return;
    }

    // Choose clean clinical scale length (10, 20, 50, or 100 mm) fitting ~40-90 px
    const candidates = [10, 20, 50, 100];
    let bestMm = 50;
    for (const mm of candidates) {
      const px = mm * projection.pixelsPerMm;
      if (px >= 34 && px <= 96) {
        bestMm = mm;
        break;
      }
    }
    const barPx = Math.max(20, Math.min(110, Math.round(bestMm * projection.pixelsPerMm)));
    this.axialScaleBarEl.style.width = `${barPx}px`;
    this.axialScaleLabelEl.textContent = `${bestMm} mm`;
    scaleWrap?.classList.remove('is-hidden');

    // Render RECIST 1.1 axial calipers when viewing near the maximal axial lesion slice
    this.axialCaliperSvg.textContent = '';
    if (!caliper || Math.abs(currentAxialW - caliper.sliceW) > 0.045) {
      return;
    }

    this.axialCaliperSvg.setAttribute(
      'viewBox',
      `0 0 ${projection.widthPx} ${projection.heightPx}`,
    );
    const ns = 'http://www.w3.org/2000/svg';
    const [lx1, ly1] = projection.uvToPx(caliper.longStartUv[0], caliper.longStartUv[1]);
    const [lx2, ly2] = projection.uvToPx(caliper.longEndUv[0], caliper.longEndUv[1]);
    const [sx1, sy1] = projection.uvToPx(caliper.shortStartUv[0], caliper.shortStartUv[1]);
    const [sx2, sy2] = projection.uvToPx(caliper.shortEndUv[0], caliper.shortEndUv[1]);

    const mkLine = (
      x1: number,
      y1: number,
      x2: number,
      y2: number,
      stroke: string,
      dashed = false,
    ) => {
      const line = document.createElementNS(ns, 'line');
      line.setAttribute('x1', x1.toFixed(1));
      line.setAttribute('y1', y1.toFixed(1));
      line.setAttribute('x2', x2.toFixed(1));
      line.setAttribute('y2', y2.toFixed(1));
      line.setAttribute('stroke', stroke);
      line.setAttribute('stroke-width', '1.4');
      if (dashed) line.setAttribute('stroke-dasharray', '3 2.5');
      this.axialCaliperSvg.appendChild(line);
    };

    const mkDot = (cx: number, cy: number, fill: string) => {
      const c = document.createElementNS(ns, 'circle');
      c.setAttribute('cx', cx.toFixed(1));
      c.setAttribute('cy', cy.toFixed(1));
      c.setAttribute('r', '2.2');
      c.setAttribute('fill', fill);
      this.axialCaliperSvg.appendChild(c);
    };

    mkLine(sx1, sy1, sx2, sy2, 'rgba(110, 194, 216, 0.85)', true);
    mkLine(lx1, ly1, lx2, ly2, 'rgba(240, 108, 114, 0.95)', false);
    mkDot(lx1, ly1, '#f06c72');
    mkDot(lx2, ly2, '#f06c72');

    // Clean tabular RECIST label next to caliper
    const labelText = `${Math.round(caliper.longMm)}×${Math.round(caliper.shortMm)} mm`;
    const tx = Math.min(projection.widthPx - 74, Math.max(8, Math.max(lx1, lx2) + 8));
    const ty = Math.min(projection.heightPx - 24, Math.max(20, Math.min(ly1, ly2) - 4));

    const bg = document.createElementNS(ns, 'rect');
    bg.setAttribute('x', String(tx - 4));
    bg.setAttribute('y', String(ty - 11));
    bg.setAttribute('width', String(labelText.length * 6.4 + 8));
    bg.setAttribute('height', '15');
    bg.setAttribute('rx', '3');
    bg.setAttribute('fill', 'rgba(6, 7, 10, 0.82)');
    bg.setAttribute('stroke', 'rgba(240, 108, 114, 0.45)');
    bg.setAttribute('stroke-width', '0.8');
    this.axialCaliperSvg.appendChild(bg);

    const txt = document.createElementNS(ns, 'text');
    txt.setAttribute('x', String(tx));
    txt.setAttribute('y', String(ty));
    txt.setAttribute('fill', 'rgba(255, 255, 255, 0.92)');
    txt.setAttribute('font-family', 'IBM Plex Mono, monospace');
    txt.setAttribute('font-size', '10');
    txt.textContent = labelText;
    this.axialCaliperSvg.appendChild(txt);
  }

  public getActiveRecistCaliper(): AxialRecistCaliper | null {
    if (!this.activeSegLabels || this.activeSegLabels.length === 0) return null;
    const preferred =
      this.activeSegLabels.find((s) =>
        /(seeded|gtv|tumor|tumour|neoplasm|lesion|enhancing|schwannoma)/i.test(s.name),
      ) ?? this.activeSegLabels[0];
    if (!preferred) return null;
    const vis = this.params.segVisibility[preferred.id] ?? preferred.visible ?? true;
    if (!vis || !this.params.segEnabled) return null;
    return this.activeSegMetrics.get(preferred.id)?.recistCaliper ?? null;
  }

  public switchTab(tab: InspectorTab): void {
    this.setActiveTab(tab);
  }

  isPhiHidden(): boolean {
    return this.hidePhi;
  }

  showToast(message: string, durationMs = 2400): void {
    this.toastEl.textContent = message;
    this.toastEl.classList.remove('is-hidden');
    if (this.toastTimer !== null) {
      window.clearTimeout(this.toastTimer);
    }
    this.toastTimer = window.setTimeout(() => {
      this.toastEl.classList.add('is-hidden');
      this.toastTimer = null;
    }, durationMs);
  }

  showWebGpuFallback(reason: string): void {
    const existing = this.workspaceEl.querySelector('.webgpu-fallback');
    if (existing) existing.remove();

    const card = el('div', 'webgpu-fallback');
    card.setAttribute('role', 'alert');
    card.appendChild(el('div', 'webgpu-fallback__badge', 'WebGPU Required'));
    card.appendChild(el('h2', 'webgpu-fallback__title', 'Hardware-Accelerated WebGPU Unavailable'));
    card.appendChild(
      el(
        'p',
        'webgpu-fallback__body',
        'Kinesis runs locally on your GPU using WebGPU volumetric path tracing and browser-based segmentation. Your current browser or GPU context could not initialize WebGPU.',
      ),
    );
    card.appendChild(el('div', 'webgpu-fallback__reason', reason));

    const list = el('ul', 'webgpu-fallback__list');
    const items = [
      'Chrome or Edge 113+ (desktop & Android) with Hardware Acceleration enabled',
      'Safari 18+ on macOS Sonoma/Sequoia or iOS 18+',
      'HTTPS or localhost origin (secure context required by WebGPU)',
    ];
    for (const item of items) {
      list.appendChild(el('li', undefined, item));
    }
    card.appendChild(list);

    const retryBtn = el('button', 'btn btn--accent', 'Retry WebGPU Check');
    retryBtn.type = 'button';
    retryBtn.addEventListener('click', () => window.location.reload());
    card.appendChild(retryBtn);

    this.workspaceEl.appendChild(card);
  }

  setSemanticFeedback(text: string | null): void {
    if (!text) {
      this.semanticInput.value = '';
      this.semanticFeedbackEl.textContent = '';
      this.semanticFeedbackEl.classList.add('is-hidden');
      return;
    }
    this.semanticFeedbackEl.textContent = text;
    this.semanticFeedbackEl.title = text;
    this.semanticFeedbackEl.classList.remove('is-hidden');
  }

  setPathologyReport(reportText: string, sourceCitation?: string): void {
    this.pathTextarea.value = reportText;
    this.pathSourceEl.textContent = sourceCitation || 'Custom Report';
    this.pathSourceEl.title = sourceCitation || 'Paste any pathology or radiology report';
    this.renderPathologyChips(reportText);
  }

  getPathologyReportText(): string {
    return this.pathTextarea.value;
  }

  /** Returns normalized UVW of a segment's maximal axial RECIST slice & center, if measured. */
  getSegmentFocusUvw(segId: number): [number, number, number] | null {
    const m = this.activeSegMetrics.get(segId);
    const cal = m?.recistCaliper;
    if (!cal) return null;
    const cx = Math.min(0.98, Math.max(0.02, (cal.longStartUv[0] + cal.longEndUv[0]) * 0.5));
    const cy = Math.min(0.98, Math.max(0.02, (cal.longStartUv[1] + cal.longEndUv[1]) * 0.5));
    const cz = Math.min(0.98, Math.max(0.02, cal.sliceW));
    return [cx, cy, cz];
  }

  setPathologyState(state: PathologyUiState): void {
    if (state.running !== undefined) {
      this.pathIsolateBtn.disabled = state.running;
      this.pathIsolateBtn.textContent = state.running ? 'Screening...' : 'Run Candidate Screening';
    }
    if (state.hasCentroid !== undefined) {
      this.pathFocusBtn.classList.toggle('is-hidden', !state.hasCentroid);
    }
    if (state.hasExpertSeg !== undefined) {
      this.pathExpertBtn.classList.toggle(
        'is-hidden',
        !state.hasExpertSeg || Boolean(state.showingExpertSeg),
      );
    }
    if (state.summary !== undefined) {
      if (state.summary) {
        this.pathSummaryEl.textContent = state.summary;
        this.pathSummaryEl.title = state.summary;
        this.pathSummaryEl.classList.remove('is-hidden');
      } else {
        this.pathSummaryEl.textContent = '';
        this.pathSummaryEl.classList.add('is-hidden');
      }
    }
  }

  private renderPathologyChips(reportText: string): void {
    this.pathChipsEl.textContent = '';
    const trimmed = reportText.trim();
    if (!trimmed) {
      this.pathChipsEl.classList.add('is-hidden');
      return;
    }
    const parsed = parsePathologyReport(trimmed);
    for (const chip of parsed.evidenceChips.slice(0, 6)) {
      this.pathChipsEl.appendChild(el('span', 'path-chip', chip));
    }
    this.pathChipsEl.classList.toggle('is-hidden', parsed.evidenceChips.length === 0);
  }

  setSpectraStatus(status: Partial<SpectraStatus>): void {
    this.spectraStatus = { ...this.spectraStatus, ...status };

    if (this.spectraStatus.hasSoftPosteriors) {
      this.softPosteriorsBadgeEl.textContent = 'Hardware-Trilinear Softmax Active';
      this.softPosteriorsBadgeEl.classList.add('is-active');
    } else {
      this.softPosteriorsBadgeEl.textContent = 'Run Auto-Identify to unlock neural posteriors';
      this.softPosteriorsBadgeEl.classList.remove('is-active');
    }

    if (this.spectraStatus.featSource === 'meshnet-neural') {
      this.wandFeatBadgeEl.textContent = 'MeshNet Neural 8-D';
      this.wandFeatBadgeEl.classList.add('is-active');
    } else {
      this.wandFeatBadgeEl.textContent = 'Hessian 8-D';
      this.wandFeatBadgeEl.classList.remove('is-active');
    }
  }

  setAutoAnatomyState(state: AutoAnatomyState): void {
    this.autoAnatomyRunning = state.running;
    if (state.running && state.mode) {
      this.autoAnatomyRunningMode = state.mode;
    } else if (!state.running) {
      this.autoAnatomyRunningMode = null;
    }

    if (state.summary !== undefined) {
      this.autoAnatomySummary = state.summary;
    }
    if (state.presets !== undefined) {
      this.autoAnatomyPresets = state.presets;
      this.renderSmartPresets();
    }
    if (state.activePresetId !== undefined) {
      this.autoAnatomyActivePresetId = state.activePresetId;
    }

    const allAutoBtns = [this.autoBrainBtn, this.autoCtFastBtn, this.autoCtDeepBtn];
    for (const btn of allAutoBtns) {
      btn.disabled = state.running;
      btn.classList.remove('is-running');
      btn.style.setProperty('--auto-progress', '0');
    }

    if (state.running) {
      const pct = state.pct !== undefined ? Math.max(0, Math.min(100, Math.round(state.pct))) : null;
      const progressStr = pct !== null ? String(pct / 100) : '0.15';
      const label = pct !== null ? `${pct}%` : state.message || 'Running...';
      if (this.autoAnatomyRunningMode === 'ct-fast') {
        this.autoCtFastBtn.classList.add('is-running');
        this.autoCtFastBtn.style.setProperty('--auto-progress', progressStr);
        this.autoCtFastBtnText.textContent = `Fast CT... ${label}`;
      } else if (this.autoAnatomyRunningMode === 'ct-deep') {
        this.autoCtDeepBtn.classList.add('is-running');
        this.autoCtDeepBtn.style.setProperty('--auto-progress', progressStr);
        this.autoCtDeepBtnText.textContent = `104-Organ... ${label}`;
      } else {
        this.autoBrainBtn.classList.add('is-running');
        this.autoBrainBtn.style.setProperty('--auto-progress', progressStr);
        this.autoBrainBtnText.textContent =
          pct !== null ? `Identifying... ${pct}%` : state.message || 'Identifying...';
      }
    } else {
      this.autoBrainBtnText.textContent = 'Auto-Identify Brain (18)';
      this.autoCtFastBtnText.textContent = 'Fast CT Mask';
      this.autoCtDeepBtnText.textContent = '104-Organ AI';
    }

    const hasSummary = Boolean(this.autoAnatomySummary);
    const hasPresets = this.autoAnatomyPresets.length > 0;
    this.autoAnatomyReadyEl.classList.toggle('is-hidden', !hasSummary && !hasPresets);

    if (hasSummary) {
      this.autoSummaryEl.textContent = this.autoAnatomySummary;
      this.autoSummaryEl.classList.remove('is-hidden');
    } else {
      this.autoSummaryEl.classList.add('is-hidden');
    }

    for (const [id, btn] of this.smartPresetBtns) {
      const active = id === this.autoAnatomyActivePresetId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
  }

  // Helpers

  private setActiveTab(tab: InspectorTab): void {
    this.activeTab = tab;
    for (const [id, btn] of this.tabBtns) {
      const active = id === tab;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    }
    for (const [id, panel] of this.tabPanels) {
      panel.classList.toggle('is-hidden', id !== tab);
    }
  }

  private setInspectorCollapsed(collapsed: boolean): void {
    this.inspectorCollapsed = collapsed;
    this.shellEl.dataset.inspector = this.inspectorCollapsed ? 'collapsed' : 'open';
    this.controlsToggleBtn.setAttribute('aria-pressed', String(!this.inspectorCollapsed));
  }

  private toggleInspector(): void {
    this.setInspectorCollapsed(!this.inspectorCollapsed);
  }

  private getPlaneAxis(plane: 'axial' | 'coronal' | 'sagittal'): 0 | 1 | 2 {
    return plane === 'axial' ? 2 : plane === 'coronal' ? 1 : 0;
  }

  private setActiveMobilePlane(plane: 'axial' | 'coronal' | 'sagittal'): void {
    this.activeMobilePlane = plane;
    this.workspaceEl.dataset.mobilePlane = plane;
    for (const [id, btn] of this.mobilePlaneBtns) {
      const active = id === plane;
      btn.setAttribute('aria-pressed', String(active));
      btn.classList.toggle('is-active', active);
    }
    const axis = this.getPlaneAxis(plane);
    this.mobileSliceScrubber.value = String(this.params.mprCrosshairUvw[axis]);
    updateRangeFill(this.mobileSliceScrubber);
    this.callbacks.onLayoutChange(this.layout);
  }

  private setMoreMenuOpen(open: boolean): void {
    this.moreMenuOpen = open;
    this.moreMenuEl.classList.toggle('is-hidden', !open);
    this.moreMenuBtn.setAttribute('aria-expanded', String(open));
  }

  private setCaseSheetOpen(open: boolean): void {
    this.caseSheetOpen = open;
    this.caseSheetEl.classList.toggle('is-hidden', !open);
    this.studyPillBtn.setAttribute('aria-expanded', String(open));
  }

  public setLayout(layout: LayoutMode): void {
    this.layout = layout;
    this.workspaceEl.dataset.layout = layout;
    for (const [id, btn] of this.layoutBtns) {
      const active = id === layout;
      btn.setAttribute('aria-pressed', String(active));
      btn.classList.toggle('is-active', active);
    }
    this.callbacks.onLayoutChange(layout);
  }

  private formatRenderMode(mode: RenderParams['renderMode']): string {
    if (mode === 'pathtrace') return '3D Volume';
    if (mode === 'dvr') return '3D DVR';
    return '3D MIP';
  }

  private renderTissueChips(modality: string): void {
    const chips = modality === 'MR' ? MR_TISSUE_CHIPS : CT_TISSUE_CHIPS;
    this.tissueChipsEl.textContent = '';
    this.tissueChipBtns.clear();

    for (const chip of chips) {
      const btn = el('button', 'preset-btn', chip.label);
      btn.type = 'button';
      const isActive = this.params.presetId === chip.presetId;
      btn.setAttribute('aria-pressed', String(isActive));
      if (isActive) btn.classList.add('is-active');

      btn.addEventListener('click', () => {
        this.callbacks.onSelectPreset(chip.presetId);
      });

      this.tissueChipsEl.appendChild(btn);
      this.tissueChipBtns.set(chip.presetId, btn);
    }
  }

  private updateAutoAnatomyButtonsForModality(): void {
    const isMr = this.activeCtModality === 'MR';
    this.autoBrainBtn.classList.toggle('is-hidden', !isMr);
    this.autoCtRowEl.classList.toggle('is-hidden', isMr);
  }

  private updateSoftSpectrumLabels(): void {
    const labels =
      this.activeCtModality === 'MR' ? BRAIN_SOFT_SPECTRUM_LABELS : CT_SOFT_SPECTRUM_LABELS;
    for (let i = 0; i < 4; i++) {
      if (this.softWeightSliders[i]) {
        this.softWeightSliders[i].nameEl.textContent = labels[i];
      }
    }
  }

  private renderSemanticChips(): void {
    const prompts = getSuggestedPrompts(this.activeCtModality, this.hasActivePet).slice(0, 4);
    this.semanticChipsEl.innerHTML = '';
    for (const prompt of prompts) {
      const chip = el('button', 'semantic-chip', prompt);
      chip.type = 'button';
      chip.addEventListener('mousedown', (e) => {
        e.preventDefault();
      });
      chip.addEventListener('click', () => {
        this.semanticInput.value = prompt;
        this.semanticChipsEl.classList.add('is-hidden');
        this.semanticInput.blur();
        this.callbacks.onSemanticQuery(prompt);
      });
      this.semanticChipsEl.appendChild(chip);
    }
  }

  private createMaskModeControl(targetMap: Map<SegMaskMode, HTMLButtonElement>): HTMLElement {
    const seg = el('div', 'segmented mask-mode-seg');
    seg.setAttribute('role', 'group');
    seg.setAttribute('aria-label', 'Segmentation mask mode');
    const modes: Array<{ id: SegMaskMode; label: string; title: string }> = [
      { id: 'overlay', label: 'Overlay', title: 'Tint anatomy over full volume' },
      { id: 'isolate', label: 'Isolate', title: 'Isolate visible structures only' },
      { id: 'glass', label: 'Glass', title: 'Frosted glass shell around visible structures' },
    ];
    for (const m of modes) {
      const btn = el('button', 'segmented__item', m.label);
      btn.type = 'button';
      btn.title = m.title;
      const active = this.params.segMaskMode === m.id;
      btn.setAttribute('aria-pressed', String(active));
      if (active) btn.classList.add('is-active');
      btn.addEventListener('click', () => {
        this.callbacks.onParamsChange({ segMaskMode: m.id });
      });
      seg.appendChild(btn);
      targetMap.set(m.id, btn);
    }
    return seg;
  }

  private renderSmartPresets(): void {
    this.smartPresetsEl.textContent = '';
    this.smartPresetBtns.clear();

    for (const preset of this.autoAnatomyPresets) {
      const btn = el('button', 'preset-btn', preset.name);
      btn.type = 'button';
      btn.title = preset.subtitle;
      const isActive = preset.id === this.autoAnatomyActivePresetId;
      btn.setAttribute('aria-pressed', String(isActive));
      if (isActive) btn.classList.add('is-active');

      btn.addEventListener('click', () => {
        this.callbacks.onApplySmartPreset(preset);
      });

      this.smartPresetsEl.appendChild(btn);
      this.smartPresetBtns.set(preset.id, btn);
    }
  }

  private renderSegmentList(): void {
    this.segListEl.innerHTML = '';
    this.segRowEls.clear();
    const labels = this.activeSegLabels;
    if (!labels || labels.length === 0) return;

    for (const seg of labels) {
      const defaultVisible = seg.visible ?? true;
      const defaultOpacity = seg.opacity ?? 1.0;
      const isVisible = this.params.segVisibility[seg.id] ?? defaultVisible;
      const opacity = isVisible
        ? (this.params.segOrganOpacity[seg.id] ?? defaultOpacity)
        : 0;

      const row = el('div', isVisible ? 'seg-row' : 'seg-row seg-row--hidden');
      row.setAttribute('role', 'button');
      row.tabIndex = 0;
      const metrics = this.activeSegMetrics.get(seg.id);
      row.title = metrics
        ? formatSegmentMetricsTooltip(seg.name, metrics, this.activeCtModality)
        : isVisible
          ? `Hide ${seg.name}`
          : `Show ${seg.name}`;

      const r = Math.round(seg.color[0] * 255);
      const g = Math.round(seg.color[1] * 255);
      const b = Math.round(seg.color[2] * 255);
      row.style.setProperty('--seg-color', `rgb(${r}, ${g}, ${b})`);

      row.appendChild(el('span', 'seg-row__swatch'));
      const infoWrap = el('div', 'seg-row__info');
      infoWrap.appendChild(el('span', 'seg-row__name', seg.name));
      if (metrics) {
        infoWrap.appendChild(el('span', 'seg-row__metrics', formatSegmentMetricsInline(metrics)));
      }
      row.appendChild(infoWrap);

      const slider = el('input', 'seg-row__slider');
      slider.type = 'range';
      slider.min = '0';
      slider.max = '1';
      slider.step = '0.02';
      slider.value = String(opacity);
      slider.title = `${seg.name} opacity (${Math.round(opacity * 100)}%)`;
      updateRangeFill(slider);

      const stopProp = (e: Event): void => {
        e.stopPropagation();
      };
      slider.addEventListener('click', stopProp);
      slider.addEventListener('pointerdown', stopProp);
      slider.addEventListener('mousedown', stopProp);
      slider.addEventListener('keydown', stopProp);
      slider.addEventListener('input', (e) => {
        e.stopPropagation();
        const val = Number(slider.value);
        updateRangeFill(slider);
        slider.title = `${seg.name} opacity (${Math.round(val * 100)}%)`;
        this.callbacks.onSetSegOrganOpacity(seg.id, val);
      });
      row.appendChild(slider);

      const soloBtn = el('button', 'seg-solo-btn', 'Solo');
      soloBtn.type = 'button';
      soloBtn.title = `Solo / un-solo ${seg.name}`;
      soloBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        this.callbacks.onSoloSegment(seg.id);
      });
      row.appendChild(soloBtn);

      const eyeEl = el('span', 'seg-row__eye', isVisible ? 'ON' : 'OFF');
      row.appendChild(eyeEl);

      row.addEventListener('click', () => {
        this.callbacks.onToggleSegment(seg.id);
      });
      row.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          this.callbacks.onToggleSegment(seg.id);
        }
      });

      this.segListEl.appendChild(row);
      this.segRowEls.set(seg.id, {
        row,
        eyeEl,
        slider,
        defaultOpacity,
        defaultVisible,
        name: seg.name,
      });
    }
  }

  private syncSegmentRows(): void {
    for (const [segId, entry] of this.segRowEls) {
      const isVisible = this.params.segVisibility[segId] ?? entry.defaultVisible;
      const opacity = isVisible
        ? (this.params.segOrganOpacity[segId] ?? entry.defaultOpacity)
        : 0;
      const metrics = this.activeSegMetrics.get(segId);
      entry.row.classList.toggle('seg-row--hidden', !isVisible);
      entry.row.title = metrics
        ? formatSegmentMetricsTooltip(entry.name, metrics, this.activeCtModality)
        : isVisible
          ? `Hide ${entry.name}`
          : `Show ${entry.name}`;
      entry.eyeEl.textContent = isVisible ? 'ON' : 'OFF';
      if (document.activeElement !== entry.slider) {
        entry.slider.value = String(opacity);
        updateRangeFill(entry.slider);
      }
      entry.slider.title = `${entry.name} opacity (${Math.round(opacity * 100)}%)`;
    }
  }

  private createMprViewport(
    plane: 'axial' | 'coronal' | 'sagittal',
    title: string,
  ): { container: HTMLElement; canvas: HTMLCanvasElement; sliceBadge: HTMLElement } {
    const container = el('section', `viewport viewport--${plane}`);
    container.dataset.plane = plane;

    const canvas = el('canvas');
    container.appendChild(canvas);

    container.appendChild(el('div', 'viewport__label', title));

    const meta = el('div', 'viewport__meta');
    const sliceBadge = el('span');
    this.setBadgePair(sliceBadge, '0', ' / 0');
    meta.appendChild(sliceBadge);
    container.appendChild(meta);

    const dirs = ORIENTATION_MARKERS[plane];
    const mkOrient = (letter: string, pos: Partial<CSSStyleDeclaration>): HTMLElement => {
      const node = el('span', 'viewport__orient', letter);
      Object.assign(node.style, pos);
      return node;
    };

    container.appendChild(
      mkOrient(dirs.top, { top: '6px', left: '50%', transform: 'translateX(-50%)' }),
    );
    container.appendChild(
      mkOrient(dirs.bottom, { bottom: '6px', left: '50%', transform: 'translateX(-50%)' }),
    );
    container.appendChild(
      mkOrient(dirs.left, { left: '8px', top: '50%', transform: 'translateY(-50%)' }),
    );
    container.appendChild(
      mkOrient(dirs.right, { right: '8px', top: '50%', transform: 'translateY(-50%)' }),
    );

    return { container, canvas, sliceBadge };
  }

  private setBadgePair(container: HTMLElement, boldText: string, suffix: string): void {
    container.textContent = '';
    const b = document.createElement('b');
    b.textContent = boldText;
    container.appendChild(b);
    container.appendChild(document.createTextNode(suffix));
  }

  private createSwitch(checked: boolean, onChange: (checked: boolean) => void): HTMLButtonElement {
    const btn = el('button', 'switch');
    btn.type = 'button';
    btn.setAttribute('role', 'switch');
    btn.setAttribute('aria-checked', String(checked));
    btn.addEventListener('click', () => {
      const next = btn.getAttribute('aria-checked') !== 'true';
      btn.setAttribute('aria-checked', String(next));
      onChange(next);
    });
    return btn;
  }

  private createSlider(
    label: string,
    min: number,
    max: number,
    step: number,
    initial: number,
    format: (v: number) => string,
    onInput: (v: number) => void,
  ): SliderControl {
    const field = el('div', 'field');
    const row = el('div', 'field__row');
    const nameEl = el('span', 'field__name', label);
    row.appendChild(nameEl);
    const valueEl = el('span', 'field__value', format(initial));
    row.appendChild(valueEl);
    field.appendChild(row);

    const input = el('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(initial);
    updateRangeFill(input);

    input.addEventListener('input', () => {
      const v = Number(input.value);
      updateRangeFill(input);
      valueEl.textContent = format(v);
      onInput(v);
    });

    field.appendChild(input);
    return { input, nameEl, valueEl, format };
  }

  private setSliderValue(ctrl: SliderControl, value: number): void {
    ctrl.input.value = String(value);
    updateRangeFill(ctrl.input);
    ctrl.valueEl.textContent = ctrl.format(value);
  }

  private createNumberInput(
    value: string,
    step: string,
    min: string,
    max: string,
  ): HTMLInputElement {
    const input = el('input', 'num-input');
    input.type = 'number';
    input.value = value;
    input.step = step;
    input.min = min;
    input.max = max;
    return input;
  }

  private bindKeyboardShortcuts(): void {
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (this.caseSheetOpen) {
          this.setCaseSheetOpen(false);
        }
        if (this.moreMenuOpen) {
          this.setMoreMenuOpen(false);
        }
        if (this.seedModeActive) {
          this.setSeedMode(false);
          this.callbacks.onToggleSeedMode(false);
        }
        return;
      }

      const key = e.key.toLowerCase();

      // Meta+K / Ctrl+K toggles Case & Import Sheet even from inputs
      if ((e.metaKey || e.ctrlKey) && !e.altKey && key === 'k') {
        e.preventDefault();
        this.setCaseSheetOpen(!this.caseSheetOpen);
        return;
      }

      if (isEditableTarget(e.target)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === '/') {
        e.preventDefault();
        if (this.inspectorCollapsed) {
          this.setInspectorCollapsed(false);
        }
        this.setActiveTab('view');
        this.advancedDetailsEl.open = true;
        this.semanticInput.focus();
        this.semanticInput.select();
        return;
      }

      if (e.code === 'Space' || e.key === ' ') {
        e.preventDefault();
        const nextMode: CutawayMode = this.params.cutawayMode === 'quad' ? 'none' : 'quad';
        this.callbacks.onParamsChange({ cutawayMode: nextMode });
        return;
      }

      if (key === 'c') {
        this.callbacks.onParamsChange({ cutPlaneShading: !this.params.cutPlaneShading });
        return;
      }

      if (key === '1') {
        this.setLayout('quad');
        return;
      }
      if (key === '2') {
        this.setLayout('3d');
        return;
      }
      if (key === '3') {
        this.setLayout('mpr');
        return;
      }

      if (key === 'i') {
        this.toggleInspector();
        return;
      }

      if (key === 'r') {
        this.callbacks.onResetCamera();
        return;
      }

      if (key === 'k') {
        e.preventDefault();
        this.setCaseSheetOpen(!this.caseSheetOpen);
      }
    });
  }

  private bindDragAndDrop(): void {
    const setDragging = (active: boolean): void => {
      this.shellEl.dataset.dragging = String(active);
      this.dropOverlayEl.classList.toggle('is-visible', active);
    };

    window.addEventListener('dragenter', (e) => {
      e.preventDefault();
      this.dragDepth += 1;
      setDragging(true);
    });

    window.addEventListener('dragover', (e) => {
      e.preventDefault();
    });

    window.addEventListener('dragleave', (e) => {
      e.preventDefault();
      this.dragDepth = Math.max(0, this.dragDepth - 1);
      if (this.dragDepth === 0) {
        setDragging(false);
      }
    });

    window.addEventListener('drop', (e) => {
      e.preventDefault();
      this.dragDepth = 0;
      setDragging(false);
      if (e.dataTransfer?.items && e.dataTransfer.items.length > 0) {
        this.callbacks.onDropItems(e.dataTransfer.items);
      }
    });
  }
}
