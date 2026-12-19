import type { Modality, Vec4, VolumeData } from '../core/types';

export type SegSourceKind = 'none' | 'meshnet18' | 'ct-fast' | 'totalseg' | 'preloaded';

export interface SemanticCompileContext {
  modality: Modality;
  hasSeg: boolean;
  segSource: SegSourceKind;
  hasPet: boolean;
  segmentLabels?: VolumeData['segmentLabels'];
}

export interface SemanticOpticalRecipe {
  query: string;
  summary: string;
  matchedConcepts: string[];
  needsAutoAnatomy: 'brain' | 'ct-fast' | 'ct-deep' | null;
  presetId?: string;
  cutawayMode?: 'none' | 'half' | 'quad' | 'slab';
  cutPlaneShading?: boolean;
  cameraView?: 'anterior' | 'posterior' | 'left' | 'right' | 'superior' | 'isometric';
  segEnabled?: boolean;
  segMaskMode?: 'overlay' | 'isolate' | 'glass';
  segVisibility?: Record<number, boolean>;
  segOrganOpacity?: Record<number, number>;
  softPosteriorsEnabled?: boolean;
  softPosteriorWeights?: Vec4;
  geometryBoost?: { vesselness: number; sheetness: number; blobness: number; edgeGlass: number };
  petEnabled?: boolean;
}

type ClauseAction = 'show' | 'hide' | 'glass';

interface ConceptDef {
  id: string;
  label: string;
  /** Weighted clinical/anatomical synonyms (matched longest-first) */
  terms: string[];
  /** MeshNet-18 Brain MRI class IDs (1..17) */
  meshnetIds?: number[];
  /** Optional MeshNet-18 glass context IDs when this concept is highlighted */
  meshnetGlassIds?: Array<{ id: number; opacity: number }>;
  /** Fast CT Anatomy class IDs (1..7) */
  ctFastIds?: number[];
  /** TotalSegmentator mapped clinical group IDs */
  totalsegIds?: number[];
  /** Keywords to fuzzy-match against custom preloaded DICOM-SEG label names */
  preloadedKeywords?: string[];
  /** Preferred modality presets when highlighted */
  presetMr?: string;
  presetCt?: string;
  /** Preferred CT preset when hidden/peeled (e.g., hiding skull/bone) */
  presetCtOnHide?: string;
  /** Auto-anatomy engine preference if scan is not yet segmented */
  autoMr?: 'brain';
  autoCt?: 'ct-fast' | 'ct-deep';
  /** Geometry boost contributions */
  vesselness?: number;
  sheetness?: number;
  blobness?: number;
  edgeGlass?: number;
  /** Soft posterior weight hints: MR [Cortex, WM, Ventricles, Subcortical], CT [Bone, Vessels, BrainOrgans, Airways] */
  softMr?: Vec4;
  softCt?: Vec4;
  enableSoftPosteriors?: boolean;
  /** Preferred mask mode when this concept is highlighted */
  preferredMaskMode?: 'overlay' | 'isolate' | 'glass';
  /** Enables PET overlay if available */
  preferPet?: boolean;
  /** Special behavior flag for table removal */
  isTableClean?: boolean;
  /** Special behavior flag for global glass shell context */
  isGlassContext?: boolean;
}

const ALL_MESHNET_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const ALL_CT_FAST_IDS = [1, 2, 3, 4, 5, 6, 7];
const ALL_TOTALSEG_IDS = [1, 2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15];

/**
 * Curated ontology covering 140+ clinical, neuroanatomical, vascular, thoracic,
 * skeletal, visceral, and oncology terms. Zero-cloud, deterministic, <2 ms lookup.
 */
const CONCEPTS: ConceptDef[] = [
  // ---------------------------------------------------------------------------
  // 1. Neuroanatomy — Circuits & Systems (MeshNet-18)
  // ---------------------------------------------------------------------------
  {
    id: 'limbic',
    label: 'Limbic circuit',
    terms: [
      'limbic circuit', 'limbic system', 'limbic', 'memory circuit', 'memory',
      'papez circuit', 'papez', 'mesial temporal', 'medial temporal',
      'temporal lobe', 'epilepsy', 'alzheimer', 'dementia',
    ],
    meshnetIds: [14, 15, 7, 3, 4],
    meshnetGlassIds: [{ id: 2, opacity: 0.10 }],
    preloadedKeywords: ['hippocampus', 'amygdala', 'thalamus', 'limbic'],
    presetMr: 'mr-brain-cortex',
    autoMr: 'brain',
    softMr: [0.12, 0.05, 0.85, 1.0],
    enableSoftPosteriors: true,
    preferredMaskMode: 'isolate',
  },
  {
    id: 'posterior_fossa',
    label: 'Posterior fossa',
    terms: [
      'posterior fossa', 'infratentorial', 'balance', 'ataxia', 'coordination',
      'cerebellopontine', 'cpa', 'hindbrain',
    ],
    meshnetIds: [6, 5, 13, 12],
    preloadedKeywords: ['cerebellum', 'brainstem', 'brain stem', 'pons', 'medulla'],
    presetMr: 'mr-brain-cortex',
    autoMr: 'brain',
    softMr: [0.15, 0.40, 0.70, 0.90],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'basal_ganglia',
    label: 'Basal ganglia',
    terms: [
      'basal ganglia', 'striatum', 'neostriatum', 'lentiform', 'lenticular',
      'extrapyramidal', 'motor nuclei', 'motor circuit', 'motor', 'parkinson',
      'movement disorder', 'subcortical nuclei', 'subcortical', 'deep nuclei',
      'deep structures', 'deep gray', 'deep grey',
    ],
    meshnetIds: [8, 9, 10, 16, 7, 17],
    meshnetGlassIds: [{ id: 2, opacity: 0.10 }],
    preloadedKeywords: ['caudate', 'putamen', 'pallidum', 'thalamus', 'striatum', 'basal'],
    presetMr: 'mr-brain-cortex',
    autoMr: 'brain',
    softMr: [0.12, 0.08, 0.45, 1.0],
    enableSoftPosteriors: true,
    preferredMaskMode: 'isolate',
  },
  {
    id: 'ventricular_system',
    label: 'Ventricular system',
    terms: [
      'ventricular system', 'ventricles', 'ventricle', 'ventricular', 'csf',
      'cerebrospinal fluid', 'hydrocephalus', 'ventriculomegaly', 'choroid',
      'fluid spaces',
    ],
    meshnetIds: [3, 4, 11, 12],
    ctFastIds: [4],
    totalsegIds: [1],
    preloadedKeywords: ['ventricle', 'csf'],
    presetCt: 'ct-brain-parenchyma',
    autoMr: 'brain',
    autoCt: 'ct-fast',
    softMr: [0.10, 0.05, 1.0, 0.25],
    softCt: [0.05, 0.20, 1.0, 0.10],
    enableSoftPosteriors: true,
    preferredMaskMode: 'glass',
  },
  {
    id: 'lateral_ventricle',
    label: 'Lateral ventricles',
    terms: ['lateral ventricles', 'lateral ventricle', 'inferior lateral ventricle', 'temporal horn'],
    meshnetIds: [3, 4],
    ctFastIds: [4],
    preloadedKeywords: ['lateral ventricle'],
    autoMr: 'brain',
    autoCt: 'ct-fast',
    softMr: [0.10, 0.05, 1.0, 0.20],
    preferredMaskMode: 'glass',
  },
  {
    id: 'third_ventricle',
    label: '3rd ventricle',
    terms: ['3rd ventricle', 'third ventricle'],
    meshnetIds: [11],
    ctFastIds: [4],
    preloadedKeywords: ['3rd ventricle', 'third ventricle'],
    autoMr: 'brain',
    autoCt: 'ct-fast',
  },
  {
    id: 'fourth_ventricle',
    label: '4th ventricle',
    terms: ['4th ventricle', 'fourth ventricle'],
    meshnetIds: [12],
    ctFastIds: [4],
    preloadedKeywords: ['4th ventricle', 'fourth ventricle'],
    autoMr: 'brain',
    autoCt: 'ct-fast',
  },
  {
    id: 'white_matter',
    label: 'White matter tracts',
    terms: [
      'white matter tracts', 'white matter', 'cerebral white matter', 'tracts',
      'fibers', 'fibres', 'axons', 'corpus callosum', 'corona radiata',
      'internal capsule', 'centrum semiovale', 'myelin', 'demyelination',
      'multiple sclerosis', 'tractography', 'wm',
    ],
    meshnetIds: [1, 5, 13],
    preloadedKeywords: ['white matter'],
    presetMr: 'mr-white-matter',
    autoMr: 'brain',
    softMr: [0.08, 1.0, 0.15, 0.25],
    enableSoftPosteriors: true,
    preferredMaskMode: 'isolate',
  },
  {
    id: 'brain_whole',
    label: 'Whole brain',
    terms: [
      'whole brain', 'skull strip', 'skull-strip', 'skull stripped', 'skull-stripped',
      'brain only', 'scalp free', 'scalp-free', 'strip scalp', 'peel scalp',
      'remove scalp', 'brain parenchyma', 'encephalon', 'cerebrum', 'intracranial',
      'brain', 'stroke', 'hemorrhage', 'infarct',
    ],
    meshnetIds: ALL_MESHNET_IDS,
    ctFastIds: [3, 4],
    totalsegIds: [1],
    preloadedKeywords: ['brain', 'cortex', 'cerebr'],
    presetMr: 'mr-brain-cortex',
    presetCt: 'ct-brain-parenchyma',
    autoMr: 'brain',
    autoCt: 'ct-fast',
    softMr: [1.0, 0.85, 0.65, 0.80],
    softCt: [0.05, 0.35, 1.0, 0.08],
    enableSoftPosteriors: true,
    preferredMaskMode: 'isolate',
  },
  {
    id: 'cortex',
    label: 'Cerebral cortex',
    terms: [
      'cerebral cortex', 'cortical ribbon', 'cortex', 'cortical',
      'gray matter', 'grey matter', 'gyri', 'gyrus', 'sulci', 'sulcus',
      'neocortex', 'frontal lobe', 'parietal lobe', 'occipital lobe', 'gm',
    ],
    meshnetIds: [2],
    ctFastIds: [3],
    totalsegIds: [1],
    preloadedKeywords: ['cortex', 'gray matter', 'grey matter'],
    presetMr: 'mr-brain-cortex',
    presetCt: 'ct-brain-parenchyma',
    autoMr: 'brain',
    autoCt: 'ct-fast',
    softMr: [1.0, 0.22, 0.20, 0.25],
    enableSoftPosteriors: true,
    preferredMaskMode: 'isolate',
  },
  {
    id: 'brainstem',
    label: 'Brainstem',
    terms: [
      'brainstem', 'brain stem', 'pons', 'medulla oblongata', 'medulla',
      'midbrain', 'mesencephalon', 'tectum', 'tegmentum', 'cranial nerves',
    ],
    meshnetIds: [13, 12],
    preloadedKeywords: ['brain stem', 'brainstem', 'pons', 'medulla'],
    autoMr: 'brain',
    softMr: [0.10, 0.55, 0.50, 0.90],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'cerebellum',
    label: 'Cerebellum',
    terms: [
      'cerebellum cortex', 'cerebellar cortex', 'cerebellum white matter',
      'cerebellar white matter', 'cerebellum', 'cerebellar', 'vermis', 'arbor vitae',
    ],
    meshnetIds: [6, 5],
    preloadedKeywords: ['cerebellum', 'cerebellar'],
    autoMr: 'brain',
    preferredMaskMode: 'isolate',
  },

  // ---------------------------------------------------------------------------
  // 2. Neuroanatomy — Individual Subcortical Structures (MeshNet-18)
  // ---------------------------------------------------------------------------
  {
    id: 'hippocampus',
    label: 'Hippocampus',
    terms: ['hippocampus', 'hippocampal', 'hippocampi', 'ammon'],
    meshnetIds: [14],
    preloadedKeywords: ['hippocampus'],
    autoMr: 'brain',
    softMr: [0.12, 0.08, 0.35, 1.0],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'amygdala',
    label: 'Amygdala',
    terms: ['amygdala', 'amygdaloid', 'amygdalae'],
    meshnetIds: [15],
    preloadedKeywords: ['amygdala'],
    autoMr: 'brain',
    softMr: [0.12, 0.08, 0.30, 1.0],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'thalamus',
    label: 'Thalamus',
    terms: ['thalamus', 'thalamic', 'thalami', 'diencephalon'],
    meshnetIds: [7],
    preloadedKeywords: ['thalamus'],
    autoMr: 'brain',
    softMr: [0.12, 0.10, 0.35, 1.0],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'caudate',
    label: 'Caudate',
    terms: ['caudate nucleus', 'caudate'],
    meshnetIds: [8],
    preloadedKeywords: ['caudate'],
    autoMr: 'brain',
    softMr: [0.12, 0.10, 0.35, 1.0],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'putamen',
    label: 'Putamen',
    terms: ['putamen'],
    meshnetIds: [9],
    preloadedKeywords: ['putamen'],
    autoMr: 'brain',
    softMr: [0.12, 0.10, 0.25, 1.0],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'pallidum',
    label: 'Pallidum',
    terms: ['globus pallidus', 'pallidum', 'pallidal'],
    meshnetIds: [10],
    preloadedKeywords: ['pallidum'],
    autoMr: 'brain',
    softMr: [0.12, 0.10, 0.25, 1.0],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'accumbens',
    label: 'Accumbens',
    terms: ['nucleus accumbens', 'accumbens'],
    meshnetIds: [16],
    preloadedKeywords: ['accumbens'],
    autoMr: 'brain',
    preferredMaskMode: 'isolate',
  },
  {
    id: 'ventral_dc',
    label: 'Ventral DC',
    terms: ['ventral dc', 'ventral diencephalon', 'hypothalamus', 'substantia nigra', 'subthalamic'],
    meshnetIds: [17],
    preloadedKeywords: ['ventral dc', 'hypothalamus'],
    autoMr: 'brain',
    preferredMaskMode: 'isolate',
  },

  // ---------------------------------------------------------------------------
  // 3. Vascular & Angiography (CT & MR)
  // ---------------------------------------------------------------------------
  {
    id: 'vessels_deep',
    label: 'Named vessels',
    terms: [
      'internal carotid', 'carotid arteries', 'carotid artery', 'carotids', 'carotid',
      'circle of willis', 'willis', 'aorta', 'aortic arch', 'aortic', 'vena cava',
      'inferior vena cava', 'superior vena cava', 'pulmonary artery', 'coronary',
      'jugular', 'basilar', 'vertebral artery', 'mca', 'aca', 'pca',
    ],
    ctFastIds: [2],
    totalsegIds: [5, 6],
    preloadedKeywords: ['vessel', 'artery', 'aorta', 'carotid', 'vein', 'vena'],
    presetCt: 'ct-cta-vascular',
    presetMr: 'mr-angio-vessels',
    autoCt: 'ct-deep',
    vesselness: 0.85,
    softCt: [0.22, 1.0, 0.12, 0.08],
    enableSoftPosteriors: true,
    preferredMaskMode: 'isolate',
  },
  {
    id: 'vessels',
    label: 'Vascular tree',
    terms: [
      'cerebral vessels', 'vascular tree', 'blood vessels', 'vessels', 'vessel',
      'vascular', 'vasculature', 'arteries', 'artery', 'arterial', 'veins', 'vein',
      'venous', 'angiography', 'angio', 'cta', 'mra', 'aneurysm', 'stenosis', 'avm',
    ],
    ctFastIds: [2],
    totalsegIds: [5, 6],
    preloadedKeywords: ['vessel', 'artery', 'vein', 'aorta', 'vascular'],
    presetCt: 'ct-cta-vascular',
    presetMr: 'mr-angio-vessels',
    autoCt: 'ct-fast',
    vesselness: 0.85,
    softCt: [0.22, 1.0, 0.12, 0.08],
    enableSoftPosteriors: true,
    preferredMaskMode: 'isolate',
  },

  // ---------------------------------------------------------------------------
  // 4. Oncology, Nodules & Lesions (CT, MR, PET)
  // ---------------------------------------------------------------------------
  {
    id: 'oncology_nodules',
    label: 'Nodules & lesions',
    terms: [
      'lung nodules', 'lung nodule', 'pulmonary nodules', 'pulmonary nodule',
      'nodules', 'nodule', 'lesions', 'lesion', 'tumors', 'tumor', 'tumours', 'tumour',
      'metastases', 'metastasis', 'mets', 'cancer', 'malignancy', 'oncology',
      'lymph nodes', 'lymph node', 'adenopathy', 'neoplasm', 'mass', 'masses',
      'glioma', 'glioblastoma', 'meningioma', 'carcinoma', 'sarcoma',
      'hypermetabolic', 'fdg', 'suv', 'pet', 'avid',
    ],
    preloadedKeywords: ['tumor', 'tumour', 'lesion', 'nodule', 'mass', 'node', 'met', 'gtv', 'ctv', 'ptv'],
    presetCt: 'ct-soft-tissue-mauve',
    presetMr: 'mr-white-matter',
    blobness: 0.8,
    preferPet: true,
  },

  // ---------------------------------------------------------------------------
  // 5. Structural Geometry — Sheets / Membranes & Glass Shell
  // ---------------------------------------------------------------------------
  {
    id: 'sheets_membranes',
    label: 'Membranes & fissures',
    terms: [
      'membranes', 'membrane', 'fissures', 'fissure', 'sheets', 'sheet',
      'ribbon', 'dura', 'falx', 'tentorium', 'pleura', 'pericardium',
      'septum', 'lamina',
    ],
    sheetness: 0.8,
  },
  {
    id: 'glass_context',
    label: 'Glass context',
    terms: [
      'glass head', 'glass body', 'glass context', 'glass shell', 'translucent head',
      'wireframe', 'edge glass', 'edges', 'silhouette', 'contours', 'contour',
      'hologram', 'xray', 'x-ray',
    ],
    edgeGlass: 0.75,
    preferredMaskMode: 'glass',
    isGlassContext: true,
  },

  // ---------------------------------------------------------------------------
  // 6. Skeletal / Bone / Spine (CT)
  // ---------------------------------------------------------------------------
  {
    id: 'spine_ribs',
    label: 'Spine & ribs',
    terms: [
      'spine', 'spinal', 'vertebrae', 'vertebra', 'vertebral', 'cervical spine',
      'thoracic spine', 'lumbar spine', 'sacrum', 'ribs', 'rib', 'ribcage',
      'sternum', 'clavicle', 'pelvis', 'femur',
    ],
    ctFastIds: [1],
    totalsegIds: [3, 12],
    preloadedKeywords: ['spine', 'vertebra', 'rib', 'sternum', 'pelvis', 'bone'],
    presetCt: 'ct-bone-monochrome',
    presetCtOnHide: 'ct-soft-tissue-only',
    autoCt: 'ct-deep',
    softCt: [1.0, 0.25, 0.12, 0.08],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'skull_bone',
    label: 'Skull & bone',
    terms: [
      'cortical bone', 'skull', 'cranium', 'cranial', 'calvarium', 'mandible', 'jaw',
      'bones', 'bone', 'bony', 'osseous', 'skeleton', 'skeletal', 'fracture',
      'osteolytic', 'calcification', 'calcifications',
    ],
    ctFastIds: [1],
    totalsegIds: [2, 3, 12],
    preloadedKeywords: ['skull', 'bone', 'cranium', 'skeleton'],
    presetCt: 'ct-bone-monochrome',
    presetCtOnHide: 'ct-soft-tissue-only',
    autoCt: 'ct-fast',
    softCt: [1.0, 0.25, 0.12, 0.08],
    preferredMaskMode: 'isolate',
  },

  // ---------------------------------------------------------------------------
  // 7. Airways, Sinuses & Lungs (CT)
  // ---------------------------------------------------------------------------
  {
    id: 'airways_lungs',
    label: 'Airways & lungs',
    terms: [
      'airways', 'airway', 'trachea', 'tracheal', 'bronchi', 'bronchus', 'bronchial',
      'sinuses', 'sinus', 'paranasal', 'nasopharynx', 'pharynx', 'larynx',
      'lungs', 'lung', 'pulmonary', 'thorax', 'thoracic', 'emphysema',
      'pneumothorax', 'airspace',
    ],
    ctFastIds: [7],
    totalsegIds: [8, 11],
    preloadedKeywords: ['airway', 'trachea', 'lung', 'sinus', 'bronch'],
    presetCt: 'ct-lung-nodule',
    autoCt: 'ct-fast',
    softCt: [0.15, 0.22, 0.15, 1.0],
    enableSoftPosteriors: true,
    preferredMaskMode: 'glass',
  },

  // ---------------------------------------------------------------------------
  // 8. Deep Visceral & Named CT Organs (TotalSegmentator)
  // ---------------------------------------------------------------------------
  {
    id: 'liver',
    label: 'Liver',
    terms: ['liver', 'hepatic', 'hepatobiliary'],
    totalsegIds: [13],
    ctFastIds: [5],
    preloadedKeywords: ['liver', 'hepatic'],
    presetCt: 'ct-soft-tissue-only',
    autoCt: 'ct-deep',
    softCt: [0.05, 0.35, 1.0, 0.08],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'kidneys',
    label: 'Kidneys',
    terms: ['kidneys', 'kidney', 'renal'],
    totalsegIds: [15],
    ctFastIds: [5],
    preloadedKeywords: ['kidney', 'renal'],
    presetCt: 'ct-soft-tissue-only',
    autoCt: 'ct-deep',
    softCt: [0.05, 0.35, 1.0, 0.08],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'spleen',
    label: 'Spleen',
    terms: ['spleen', 'splenic'],
    totalsegIds: [14],
    ctFastIds: [5],
    preloadedKeywords: ['spleen'],
    presetCt: 'ct-soft-tissue-only',
    autoCt: 'ct-deep',
    softCt: [0.05, 0.35, 1.0, 0.08],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'heart',
    label: 'Heart',
    terms: ['heart', 'cardiac', 'myocardium', 'mediastinum', 'atrium'],
    totalsegIds: [7],
    ctFastIds: [5, 2],
    preloadedKeywords: ['heart', 'cardiac', 'myocardium'],
    presetCt: 'ct-cta-vascular',
    autoCt: 'ct-deep',
    softCt: [0.10, 0.85, 0.85, 0.10],
    preferredMaskMode: 'isolate',
  },
  {
    id: 'thyroid',
    label: 'Thyroid',
    terms: ['thyroid', 'thyroid gland'],
    totalsegIds: [9],
    ctFastIds: [5],
    preloadedKeywords: ['thyroid'],
    presetCt: 'ct-soft-tissue-only',
    autoCt: 'ct-deep',
    preferredMaskMode: 'isolate',
  },
  {
    id: 'deep_ct_organs',
    label: '104-organ CT anatomy',
    terms: [
      '104-organ', '104 organ', 'deep ct', 'deep anatomy', 'totalseg', 'totalsegmentator',
      'organs', 'viscera', 'visceral', 'abdominal', 'abdomen', 'pancreas', 'stomach',
      'bowel', 'colon', 'esophagus', 'oesophagus', 'adrenal', 'gallbladder', 'bladder',
      'prostate',
    ],
    totalsegIds: [7, 9, 13, 14, 15],
    ctFastIds: [5],
    preloadedKeywords: ['liver', 'kidney', 'spleen', 'heart', 'thyroid', 'pancreas', 'stomach'],
    presetCt: 'ct-cinematic-thorax',
    autoCt: 'ct-deep',
    softCt: [0.15, 0.45, 1.0, 0.15],
    preferredMaskMode: 'overlay',
  },

  // ---------------------------------------------------------------------------
  // 9. Soft Tissue, Fat & Table Removal (CT)
  // ---------------------------------------------------------------------------
  {
    id: 'soft_tissue',
    label: 'Soft tissue',
    terms: ['soft tissue', 'muscle', 'muscles', 'muscular', 'paraspinal'],
    ctFastIds: [5],
    preloadedKeywords: ['soft tissue', 'muscle'],
    presetCt: 'ct-soft-tissue-only',
    autoCt: 'ct-fast',
    preferredMaskMode: 'isolate',
  },
  {
    id: 'fat',
    label: 'Subcutaneous fat',
    terms: ['subcutaneous fat', 'adipose', 'fat'],
    ctFastIds: [6],
    preloadedKeywords: ['fat', 'adipose'],
    autoCt: 'ct-fast',
  },
  {
    id: 'table_clean',
    label: 'Table & headrest stripped',
    terms: [
      'remove table', 'strip table', 'no table', 'hide table', 'scanner table',
      'remove headrest', 'strip headrest', 'no headrest', 'headrest', 'table',
      'couch', 'clean anatomy', 'clean ct', 'clean',
    ],
    ctFastIds: [1, 2, 3, 4, 5, 6],
    autoCt: 'ct-fast',
    preferredMaskMode: 'isolate',
    isTableClean: true,
  },
];

// Build a sorted term lookup index (longest phrases first so multi-word phrases win).
interface TermEntry {
  term: string;
  regex: RegExp;
  concept: ConceptDef;
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

const TERM_INDEX: TermEntry[] = CONCEPTS.flatMap((concept) =>
  concept.terms.map((term) => ({
    term,
    regex: new RegExp(`(?<![a-z0-9])${escapeRegExp(term)}(?![a-z0-9])`, 'i'),
    concept,
  })),
).sort((a, b) => b.term.length - a.term.length);

// Modifier regexes
const HIDE_MODIFIER_RE =
  /(?<![a-z0-9])(hide|remove|strip|peel(?:\s+off)?|no|without|exclude|drop|suppress|mask\s+out|omit)(?![a-z0-9])/i;
const GLASS_MODIFIER_RE =
  /(?<![a-z0-9])(glass|translucent|transparent|semi-transparent|faint|ghost|dim|see-through)(?![a-z0-9])/i;
const SHOW_MODIFIER_RE =
  /(?<![a-z0-9])(highlight|isolate|only|show|focus(?:\s+on)?|reveal|expose|display|view|enhance|boost|emphasize)(?![a-z0-9])/i;

// Camera angle patterns
const CAMERA_PATTERNS: Array<{ view: NonNullable<SemanticOpticalRecipe['cameraView']>; re: RegExp; label: string }> = [
  { view: 'anterior', re: /(?<![a-z0-9])(anterior|front|frontal\s+view|ap\s+view|face\s+on)(?![a-z0-9])/i, label: 'Anterior view' },
  { view: 'posterior', re: /(?<![a-z0-9])(posterior(?!\s+fossa)|back\s+view|from\s+back|from\s+behind|pa\s+view)(?![a-z0-9])/i, label: 'Posterior view' },
  { view: 'left', re: /(?<![a-z0-9])(left\s+lateral|from\s+left|left\s+side|left\s+view|(?<!\w)left)(?![a-z0-9])/i, label: 'Left view' },
  { view: 'right', re: /(?<![a-z0-9])(right\s+lateral|from\s+right|right\s+side|right\s+view|(?<!\w)right)(?![a-z0-9])/i, label: 'Right view' },
  { view: 'superior', re: /(?<![a-z0-9])(superior|top\s+view|from\s+top|from\s+above|overhead|vertex|axial\s+view|(?<!\w)top)(?![a-z0-9])/i, label: 'Superior view' },
  { view: 'isometric', re: /(?<![a-z0-9])(3\/4|isometric|iso\s+view|(?<!\w)iso|oblique|angled)(?![a-z0-9])/i, label: 'Isometric view' },
];

// Cutaway patterns
const CUTAWAY_PATTERNS: Array<{
  mode: NonNullable<SemanticOpticalRecipe['cutawayMode']>;
  shading?: boolean;
  re: RegExp;
  label: string;
}> = [
  {
    mode: 'quad',
    shading: true,
    re: /(?<![a-z0-9])(quad(?:\s+cut)?|surgical(?:\s+cut)?|corner(?:\s+cut)?|cutaway|cut\s+away|open\s+up|inside|interior|craniotomy|resect)(?![a-z0-9])/i,
    label: 'Quad cut',
  },
  {
    mode: 'half',
    shading: true,
    re: /(?<![a-z0-9])(half(?:\s+cut)?|hemisphere|midline|bisect|split\s+view|sagittal\s+cut|coronal\s+cut)(?![a-z0-9])/i,
    label: 'Half cut',
  },
  {
    mode: 'slab',
    re: /(?<![a-z0-9])(slab|thick\s+slice|cross-section|cross\s+section)(?![a-z0-9])/i,
    label: 'Slab cut',
  },
  {
    mode: 'none',
    re: /(?<![a-z0-9])(uncut|no\s+cut|full\s+volume|unclipped|reset\s+cut)(?![a-z0-9])/i,
    label: 'Full uncut',
  },
];

interface ParsedClause {
  text: string;
  action: ClauseAction;
  opacityHint?: number;
}

/**
 * Splits a natural-language query into action-scoped clauses while preserving
 * compound clinical terms (e.g., "skull strip", "3/4", "15% glass").
 */
function parseClauses(rawQuery: string): ParsedClause[] {
  const normalized = rawQuery
    .replace(/[’']/g, "'")
    .replace(/[–—]/g, '-')
    .replace(/\s+/g, ' ')
    .trim();

  if (!normalized) return [];

  // Primary clause delimiters
  const roughClauses = normalized
    .split(/[,;·|\n]+|\b(?:while|but|except)\b/i)
    .map((s) => s.trim())
    .filter(Boolean);

  const result: ParsedClause[] = [];

  for (const clause of roughClauses) {
    // Handle inline "in glass head" / "in glass body" / "with glass ..."
    const subParts = clause
      .split(/\b(?=in\s+glass|without\s+|no\s+(?=(?:skull|bone|cortex|table|headrest|fat|soft))|hide\s+|strip\s+|peel\s+|remove\s+|highlight\s+|isolate\s+|show\s+|focus\s+on\s+)/i)
      .map((s) => s.trim())
      .filter(Boolean);

    for (const part of subParts) {
      // Extract percentage opacity hint like "15%" or "10%" or "0.15"
      let opacityHint: number | undefined;
      const pctMatch = part.match(/\b(\d{1,3})\s*%/);
      if (pctMatch) {
        const pct = parseInt(pctMatch[1], 10);
        if (Number.isFinite(pct) && pct >= 0 && pct <= 100) {
          opacityHint = Math.max(0.02, Math.min(1.0, pct / 100));
        }
      }

      // Compound phrases where "strip"/"remove" is part of a positive anatomy concept
      const isPositiveCompound =
        /(?<![a-z0-9])(skull[\s-]strip(?:ped)?|remove\s+table|strip\s+table|no\s+table|remove\s+headrest|strip\s+headrest|no\s+headrest)(?![a-z0-9])/i.test(
          part,
        );

      let action: ClauseAction = 'show';
      if (!isPositiveCompound && HIDE_MODIFIER_RE.test(part)) {
        action = 'hide';
      } else if (GLASS_MODIFIER_RE.test(part)) {
        action = 'glass';
      } else if (SHOW_MODIFIER_RE.test(part)) {
        action = 'show';
      }

      result.push({ text: part, action, opacityHint });
    }
  }

  return result;
}

/**
 * Match all non-overlapping concepts inside a single clause text (longest term first).
 */
function matchConceptsInText(text: string): ConceptDef[] {
  const matched: ConceptDef[] = [];
  const seenIds = new Set<string>();
  let remaining = text;

  for (const entry of TERM_INDEX) {
    if (seenIds.has(entry.concept.id)) continue;
    if (entry.regex.test(remaining)) {
      seenIds.add(entry.concept.id);
      matched.push(entry.concept);
      // Mask matched span so shorter sub-terms inside the same phrase don't double-fire
      remaining = remaining.replace(entry.regex, ' ');
    }
  }

  return matched;
}

function resolveConceptIds(
  concept: ConceptDef,
  schema: 'meshnet18' | 'ct-fast' | 'totalseg' | 'preloaded',
  segmentLabels?: VolumeData['segmentLabels'],
): number[] {
  if (schema === 'meshnet18') {
    return concept.meshnetIds ?? [];
  }
  if (schema === 'ct-fast') {
    return concept.ctFastIds ?? [];
  }
  if (schema === 'totalseg') {
    return concept.totalsegIds ?? concept.ctFastIds ?? [];
  }
  // Preloaded custom DICOM-SEG: fuzzy-match against segmentLabels
  if (segmentLabels && segmentLabels.length > 0) {
    const kws = concept.preloadedKeywords ?? concept.terms;
    const ids: number[] = [];
    for (const seg of segmentLabels) {
      const lowerName = seg.name.toLowerCase();
      if (kws.some((kw) => lowerName.includes(kw.toLowerCase()))) {
        ids.push(seg.id);
      }
    }
    return ids;
  }
  return [];
}

/**
 * Zero-Cloud Semantic Optical Compiler.
 * Deterministically compiles natural-language clinical queries into WebGPU optical,
 * transfer-function, segmentation, soft-posterior, geometry-boost, cutaway, and camera recipes.
 */
export function compileSemanticQuery(
  query: string,
  ctx: SemanticCompileContext,
): SemanticOpticalRecipe {
  const trimmed = query.trim();
  const matchedConcepts: string[] = [];
  const matchedConceptSet = new Set<string>();
  const summaryParts: string[] = [];

  const addConceptLabel = (label: string) => {
    if (!matchedConceptSet.has(label)) {
      matchedConceptSet.add(label);
      matchedConcepts.push(label);
    }
  };

  // 1. Detect cutaway & camera view across the full query
  let cutawayMode: SemanticOpticalRecipe['cutawayMode'];
  let cutPlaneShading: boolean | undefined;
  let cutawayLabel: string | undefined;

  for (const pat of CUTAWAY_PATTERNS) {
    if (pat.re.test(trimmed)) {
      cutawayMode = pat.mode;
      if (pat.shading !== undefined) cutPlaneShading = pat.shading;
      cutawayLabel = pat.label;
      break;
    }
  }

  let cameraView: SemanticOpticalRecipe['cameraView'];
  let cameraLabel: string | undefined;

  for (const pat of CAMERA_PATTERNS) {
    if (pat.re.test(trimmed)) {
      cameraView = pat.view;
      cameraLabel = pat.label;
      break;
    }
  }

  // 2. Parse clauses and match anatomical/optical concepts
  const clauses = parseClauses(trimmed);
  interface ClauseHit {
    concept: ConceptDef;
    action: ClauseAction;
    opacityHint?: number;
    clauseText: string;
  }
  const hits: ClauseHit[] = [];

  for (const clause of clauses) {
    const found = matchConceptsInText(clause.text);
    for (const concept of found) {
      hits.push({
        concept,
        action: clause.action,
        opacityHint: clause.opacityHint,
        clauseText: clause.text,
      });
      addConceptLabel(concept.label);
    }

    // Direct match against custom preloaded segmentLabels if no ontology term caught it
    if (found.length === 0 && ctx.segmentLabels && ctx.segmentLabels.length > 0) {
      const lowerClause = clause.text.toLowerCase();
      for (const seg of ctx.segmentLabels) {
        const lowerName = seg.name.toLowerCase();
        if (lowerName.length >= 3 && lowerClause.includes(lowerName)) {
          addConceptLabel(seg.name);
        }
      }
    }
  }

  // 3. Determine auto-anatomy trigger (`needsAutoAnatomy`) & target ID schema
  let needsAutoAnatomy: SemanticOpticalRecipe['needsAutoAnatomy'] = null;
  let wantsCtDeep = false;
  let wantsCtFast = false;
  let wantsBrain = false;

  for (const hit of hits) {
    if (ctx.modality === 'MR' && hit.concept.autoMr === 'brain') {
      wantsBrain = true;
    } else if (ctx.modality === 'CT') {
      if (hit.concept.autoCt === 'ct-deep') wantsCtDeep = true;
      else if (hit.concept.autoCt === 'ct-fast') wantsCtFast = true;
    }
  }

  if (ctx.modality === 'MR' && wantsBrain && ctx.segSource === 'none') {
    needsAutoAnatomy = 'brain';
  } else if (ctx.modality === 'CT') {
    if (wantsCtDeep && ctx.segSource !== 'totalseg') {
      needsAutoAnatomy = 'ct-deep';
    } else if (wantsCtFast && ctx.segSource === 'none') {
      needsAutoAnatomy = 'ct-fast';
    }
  }

  // Target schema for segVisibility / segOrganOpacity generation
  let targetSchema: 'meshnet18' | 'ct-fast' | 'totalseg' | 'preloaded';
  if (ctx.segSource === 'preloaded') {
    targetSchema = 'preloaded';
  } else if (ctx.segSource === 'meshnet18' || (ctx.modality === 'MR' && ctx.segSource === 'none')) {
    targetSchema = 'meshnet18';
  } else if (ctx.segSource === 'totalseg' || needsAutoAnatomy === 'ct-deep') {
    targetSchema = 'totalseg';
  } else {
    targetSchema = 'ct-fast';
  }

  // 4. Accumulate geometry boosts, presets, PET, soft posteriors, and segment actions
  const geometryBoost = { vesselness: 0, sheetness: 0, blobness: 0, edgeGlass: 0 };
  let hasGeometryBoost = false;
  let presetId: string | undefined;
  let petEnabled: boolean | undefined;
  let segMaskMode: SemanticOpticalRecipe['segMaskMode'];
  let softPosteriorsEnabled: boolean | undefined;
  let softPosteriorWeights: Vec4 | undefined;
  let isTableClean = false;

  const showIds = new Set<number>();
  const hideIds = new Set<number>();
  const glassIds = new Map<number, number>(); // id -> opacity

  // Check if global glass/wireframe/translucent was requested without a specific organ
  const hasGlobalGlassWord =
    /(?<![a-z0-9])(glass\s+head|glass\s+body|glass\s+context|glass\s+shell|wireframe|hologram|translucent\s+context)(?![a-z0-9])/i.test(
      trimmed,
    );
  if (hasGlobalGlassWord) {
    segMaskMode = 'glass';
    geometryBoost.edgeGlass = Math.max(geometryBoost.edgeGlass, 0.75);
    hasGeometryBoost = true;
  }

  // Check if "sulci" or "cortical ribbon" was mentioned -> boost sheetness
  if (/(?<![a-z0-9])(sulci|sulcus|cortical\s+ribbon)(?![a-z0-9])/i.test(trimmed)) {
    geometryBoost.sheetness = Math.max(geometryBoost.sheetness, 0.8);
    hasGeometryBoost = true;
  }

  // Check if "lung" or "pulmonary" is paired with nodules -> prefer ct-lung-nodule
  const hasLungTerm = /(?<![a-z0-9])(lung|lungs|pulmonary|nodule|nodules)(?![a-z0-9])/i.test(trimmed);

  for (const hit of hits) {
    const c = hit.concept;
    const ids = resolveConceptIds(c, targetSchema, ctx.segmentLabels);

    if (c.isTableClean) {
      isTableClean = true;
      summaryParts.push('Table stripped');
      continue;
    }

    if (c.isGlassContext) {
      segMaskMode = 'glass';
      geometryBoost.edgeGlass = Math.max(geometryBoost.edgeGlass, c.edgeGlass ?? 0.75);
      hasGeometryBoost = true;
      continue;
    }

    if (hit.action === 'hide') {
      for (const id of ids) hideIds.add(id);
      if (ctx.modality === 'CT' && c.presetCtOnHide && !presetId) {
        presetId = c.presetCtOnHide;
      }
      if (ctx.modality === 'CT' && (c.id === 'skull_bone' || c.id === 'spine_ribs')) {
        softPosteriorWeights = softPosteriorWeights
          ? [0.0, softPosteriorWeights[1], softPosteriorWeights[2], softPosteriorWeights[3]]
          : [0.0, 0.65, 1.0, 0.25];
        softPosteriorsEnabled = true;
      }
      summaryParts.push(`${c.label} hidden`);
      continue;
    }

    if (hit.action === 'glass') {
      const op = hit.opacityHint ?? 0.10;
      for (const id of ids) glassIds.set(id, op);
      geometryBoost.edgeGlass = Math.max(geometryBoost.edgeGlass, 0.55);
      hasGeometryBoost = true;
      const pctStr = `${Math.round(op * 100)}%`;
      summaryParts.push(`${c.label} ${pctStr} glass`);
      continue;
    }

    // Default action: 'show'
    for (const id of ids) showIds.add(id);

    // Apply concept's built-in glass context (e.g., Limbic circuit -> Cortex 10% glass)
    if (targetSchema === 'meshnet18' && c.meshnetGlassIds) {
      for (const g of c.meshnetGlassIds) {
        if (!glassIds.has(g.id) && !showIds.has(g.id)) {
          glassIds.set(g.id, g.opacity);
        }
      }
    }

    // Geometry boosts
    if (c.vesselness) {
      geometryBoost.vesselness = Math.max(geometryBoost.vesselness, c.vesselness);
      hasGeometryBoost = true;
    }
    if (c.sheetness) {
      geometryBoost.sheetness = Math.max(geometryBoost.sheetness, c.sheetness);
      hasGeometryBoost = true;
    }
    if (c.blobness) {
      geometryBoost.blobness = Math.max(geometryBoost.blobness, c.blobness);
      hasGeometryBoost = true;
    }
    if (c.edgeGlass) {
      geometryBoost.edgeGlass = Math.max(geometryBoost.edgeGlass, c.edgeGlass);
      hasGeometryBoost = true;
    }

    // PET activation for oncology/nodule queries
    if (c.preferPet && ctx.hasPet) {
      petEnabled = true;
    }

    // Preset selection
    if (ctx.modality === 'MR' && c.presetMr) {
      presetId = c.presetMr;
    } else if (ctx.modality === 'CT' && c.presetCt) {
      if (c.id === 'oncology_nodules' && hasLungTerm) {
        presetId = 'ct-lung-nodule';
      } else {
        presetId = c.presetCt;
      }
    }

    // Soft posteriors
    if (c.enableSoftPosteriors) {
      softPosteriorsEnabled = true;
    }
    const hint = ctx.modality === 'MR' ? c.softMr : c.softCt;
    if (hint) {
      if (!softPosteriorWeights) {
        softPosteriorWeights = [...hint] as Vec4;
      } else {
        softPosteriorWeights = [
          Math.max(softPosteriorWeights[0], hint[0]),
          Math.max(softPosteriorWeights[1], hint[1]),
          Math.max(softPosteriorWeights[2], hint[2]),
          Math.max(softPosteriorWeights[3], hint[3]),
        ];
      }
    }

    // Mask mode preference (explicit glass context takes precedence; explicit hides prefer isolate)
    if (c.preferredMaskMode && !segMaskMode) {
      if (c.preferredMaskMode === 'glass' && hideIds.size > 0 && !hasGlobalGlassWord) {
        segMaskMode = 'isolate';
      } else {
        segMaskMode = c.preferredMaskMode;
      }
    }

    summaryParts.push(c.label);
  }

  // Also check if user wrote standalone "glass" / "ghost" / "translucent" without naming a specific organ
  if (hits.length === 0 && GLASS_MODIFIER_RE.test(trimmed)) {
    geometryBoost.edgeGlass = 0.75;
    hasGeometryBoost = true;
    segMaskMode = 'glass';
    addConceptLabel('Glass edge');
    summaryParts.push('Glass translucent mode');
  }

  // Also support custom preloaded segmentLabels matched directly by name
  if (targetSchema === 'preloaded' && ctx.segmentLabels && ctx.segmentLabels.length > 0) {
    for (const clause of clauses) {
      const lower = clause.text.toLowerCase();
      for (const seg of ctx.segmentLabels) {
        if (seg.name.length >= 3 && lower.includes(seg.name.toLowerCase())) {
          if (clause.action === 'hide') hideIds.add(seg.id);
          else if (clause.action === 'glass') glassIds.set(seg.id, clause.opacityHint ?? 0.12);
          else showIds.add(seg.id);
        }
      }
    }
  }

  // 5. Build segVisibility & segOrganOpacity maps when segmentation actions exist
  let segEnabled: boolean | undefined;
  let segVisibility: Record<number, boolean> | undefined;
  let segOrganOpacity: Record<number, number> | undefined;

  const hasSegDirective =
    showIds.size > 0 || hideIds.size > 0 || glassIds.size > 0 || isTableClean;

  if (hasSegDirective) {
    segEnabled = true;
    segVisibility = {};
    segOrganOpacity = {};

    const allIds =
      targetSchema === 'meshnet18'
        ? ALL_MESHNET_IDS
        : targetSchema === 'ct-fast'
          ? ALL_CT_FAST_IDS
          : targetSchema === 'totalseg'
            ? ALL_TOTALSEG_IDS
            : (ctx.segmentLabels ?? []).map((s) => s.id);

    if (isTableClean && showIds.size === 0 && hideIds.size === 0 && glassIds.size === 0) {
      // Clean anatomy preset: remove table (class 0), keep anatomy with balanced opacities
      const cleanOpacities: Record<number, number> = {
        1: 0.95,
        2: 0.95,
        3: 0.45,
        4: 0.40,
        5: 0.18,
        6: 0.06,
        7: 0.0,
      };
      for (const id of allIds) {
        const op = cleanOpacities[id] ?? 0.85;
        segVisibility[id] = op > 0;
        segOrganOpacity[id] = op;
      }
      if (!segMaskMode) segMaskMode = 'isolate';
    } else if (showIds.size > 0) {
      // Focus/isolate mode: only explicitly shown + glass structures are visible
      for (const id of allIds) {
        if (hideIds.has(id)) {
          segVisibility[id] = false;
          segOrganOpacity[id] = 0.0;
        } else if (showIds.has(id)) {
          segVisibility[id] = true;
          segOrganOpacity[id] = 1.0;
        } else if (glassIds.has(id)) {
          segVisibility[id] = true;
          segOrganOpacity[id] = glassIds.get(id)!;
        } else {
          segVisibility[id] = false;
          segOrganOpacity[id] = 0.0;
        }
      }
      if (!segMaskMode) segMaskMode = 'isolate';
    } else {
      // Hide-only or glass-only directives: keep all other anatomy visible!
      for (const id of allIds) {
        if (hideIds.has(id)) {
          segVisibility[id] = false;
          segOrganOpacity[id] = 0.0;
        } else if (glassIds.has(id)) {
          segVisibility[id] = true;
          segOrganOpacity[id] = glassIds.get(id)!;
        } else {
          // For ct-fast, keep airways (7) off unless requested, fat (6) subtle
          if (targetSchema === 'ct-fast' && id === 7) {
            segVisibility[id] = false;
            segOrganOpacity[id] = 0.0;
          } else if (targetSchema === 'ct-fast' && id === 6) {
            segVisibility[id] = true;
            segOrganOpacity[id] = 0.08;
          } else {
            segVisibility[id] = true;
            segOrganOpacity[id] = 0.92;
          }
        }
      }
      if (!segMaskMode) segMaskMode = 'isolate';
    }
  }

  // 6. Finalize summary string
  if (hasGlobalGlassWord && !summaryParts.some((s) => /glass/i.test(s))) {
    summaryParts.push('Glass context');
  }
  if (petEnabled) {
    summaryParts.push('PET SUV on');
  }
  if (cutawayLabel) {
    summaryParts.push(cutawayLabel);
  }
  if (cameraLabel) {
    summaryParts.push(cameraLabel);
  }

  const dedupedSummary = Array.from(new Set(summaryParts));
  const summary =
    dedupedSummary.length > 0
      ? dedupedSummary.join(' · ')
      : trimmed.length > 0
        ? 'No anatomical concepts matched — keeping current optical view'
        : 'Ready for anatomical query';

  const recipe: SemanticOpticalRecipe = {
    query: trimmed,
    summary,
    matchedConcepts,
    needsAutoAnatomy,
  };

  if (presetId) recipe.presetId = presetId;
  if (cutawayMode) recipe.cutawayMode = cutawayMode;
  if (cutPlaneShading !== undefined) recipe.cutPlaneShading = cutPlaneShading;
  if (cameraView) recipe.cameraView = cameraView;
  if (segEnabled !== undefined) recipe.segEnabled = segEnabled;
  if (segMaskMode) recipe.segMaskMode = segMaskMode;
  if (segVisibility) recipe.segVisibility = segVisibility;
  if (segOrganOpacity) recipe.segOrganOpacity = segOrganOpacity;
  if (softPosteriorsEnabled !== undefined) recipe.softPosteriorsEnabled = softPosteriorsEnabled;
  if (softPosteriorWeights) recipe.softPosteriorWeights = softPosteriorWeights;
  if (hasGeometryBoost) recipe.geometryBoost = geometryBoost;
  if (petEnabled !== undefined) recipe.petEnabled = petEnabled;

  return recipe;
}

/**
 * Returns 4 crisp, modality-tailored 1-click example prompts for the Semantic Optical Compiler UI.
 */
export function getSuggestedPrompts(modality: Modality, hasPet: boolean): string[] {
  if (modality === 'MR') {
    return [
      'Limbic circuit, glass cortex',
      'Posterior fossa & brainstem',
      'Ventricles in glass head',
      'White matter tracts, quad cut',
    ];
  }

  if (modality === 'CT') {
    if (hasPet) {
      return [
        'Highlight hypermetabolic lesions & PET',
        'Strip skull, show brain & ventricles',
        'Highlight carotid & cerebral vessels',
        'Deep 104-organ CT anatomy',
      ];
    }
    return [
      'Strip skull, show brain & ventricles',
      'Highlight carotid & cerebral vessels',
      'Airways & sinuses in glass head',
      'Deep 104-organ CT anatomy',
    ];
  }

  return [
    'Highlight hypermetabolic nodules & tumors',
    'Translucent glass anatomy, quad cut',
    'Highlight vascular tree',
    'Full uncut anterior view',
  ];
}
