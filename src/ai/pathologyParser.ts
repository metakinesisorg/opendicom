/**
 * Client-Side Clinical Pathology & Radiology Report Parser + Verified TCIA/GDC Case Reports.
 *
 * Extracts structured spatial, morphological, metabolic, and staging priors from free-text
 * pathology/radiology reports so the 3D Pathology Tumor Isolator can localize and segment
 * malignant lesions directly in patient-space (LPS) CT, MRI, and 18F-FDG PET-CT volumes.
 */

export type PathologyTumorType =
  | 'glioblastoma'
  | 'schwannoma'
  | 'meningioma'
  | 'lung-carcinoma'
  | 'fdg-malignancy'
  | 'head-neck-scc'
  | 'metastasis'
  | 'generic-mass';

export type PathologyLaterality = 'left' | 'right' | 'bilateral' | 'midline' | 'unspecified';

export type PathologyAnatomicRegion =
  | 'frontal'
  | 'parietal'
  | 'temporal'
  | 'occipital'
  | 'parieto-occipital'
  | 'cpa-posterior-fossa'
  | 'brain-any'
  | 'upper-lung'
  | 'mid-lung'
  | 'lower-lung'
  | 'lung-any'
  | 'thorax-wholebody'
  | 'oral-neck'
  | 'unspecified';

export interface PathologySignatures {
  ringEnhancing: boolean;
  necroticCore: boolean;
  contrastEnhancing: boolean;
  solidLungMass: boolean;
  hypermetabolicFdg: boolean;
  cystic: boolean;
  calcified: boolean;
}

export interface ParsedPathologyReport {
  rawText: string;
  tumorType: PathologyTumorType;
  histologyLabel: string;
  laterality: PathologyLaterality;
  anatomicRegion: PathologyAnatomicRegion;
  signatures: PathologySignatures;
  expectedDiameterMm: number | null;
  /** Optional explicit 1-based slice/image pointer parsed from radiology notes (e.g. "slice 84", "Se 3 Im 112"). */
  sliceHint: number | null;
  stage: string | null;
  grade: string | null;
  biomarkers: string[];
  evidenceChips: string[];
}

export interface ShowcasePathologyRecord {
  caseId: string;
  sourceCitation: string;
  /** Strictly unmodified verified fields from TCIA / NCI GDC clinical tables (no visual leakage). */
  verifiedMetadata: Array<{ label: string; value: string }>;
  /** Optional default clinical screening note for candidate localization. */
  reportText: string;
}

/**
 * Verified clinical metadata strictly from TCIA & NCI GDC tables, clearly separated
 * from optional user-editable clinical screening notes.
 */
export const SHOWCASE_PATHOLOGY_REPORTS: Record<string, ShowcasePathologyRecord> = {
  'nsclc-lung-tumor': {
    caseId: 'nsclc-lung-tumor',
    sourceCitation: 'TCIA NSCLC-Radiomics',
    verifiedMetadata: [
      { label: 'Collection', value: 'NSCLC-Radiomics (CC BY 3.0)' },
      { label: 'Demographics', value: '65y Female' },
      { label: 'Histology', value: 'Large cell lung carcinoma' },
      { label: 'Stage', value: 'Stage IIIB (cT4 N0 M0)' },
      { label: 'Expert SEG', value: 'GTV-1, Lungs, Spinal Cord' },
    ],
    reportText:
      'Non-small cell lung carcinoma (large cell), Stage IIIB cT4 N0 M0. Right upper lobe primary pulmonary neoplasm (~6.0 cm).',
  },
  'upenn-gbm': {
    caseId: 'upenn-gbm',
    sourceCitation: 'TCIA UPENN-GBM',
    verifiedMetadata: [
      { label: 'Collection', value: 'UPENN-GBM (CC BY 4.0)' },
      { label: 'Demographics', value: '69y Male' },
      { label: 'Diagnosis', value: 'Glioblastoma (de novo)' },
      { label: 'IDH1', value: 'Wildtype' },
      { label: 'Resection', value: 'GTR >90% · OS 561d' },
    ],
    reportText:
      'Glioblastoma, WHO Grade IV, IDH1 wildtype. Right parieto-occipital ring-enhancing mass with necrotic core (~4.8 cm).',
  },
  'yale-mets-baseline': {
    caseId: 'yale-mets-baseline',
    sourceCitation: 'TCIA Yale-Brain-Mets-Longitudinal',
    verifiedMetadata: [
      { label: 'Collection', value: 'Yale-Brain-Mets-Longitudinal (CC BY 4.0)' },
      { label: 'Subject', value: 'YG_2AYR5TVNJSOE (2019-12-20)' },
      { label: 'Diagnosis', value: 'Brain Metastasis (Baseline)' },
      { label: 'Sequence', value: 'T1+C Post-Gd (0.9 mm iso, skull-stripped)' },
    ],
    reportText:
      'Brain metastasis, right parieto-occipital ring-enhancing cystic lesion (~3.0 cm), slice 107.',
  },
  'yale-mets-followup': {
    caseId: 'yale-mets-followup',
    sourceCitation: 'TCIA Yale-Brain-Mets-Longitudinal',
    verifiedMetadata: [
      { label: 'Collection', value: 'Yale-Brain-Mets-Longitudinal (CC BY 4.0)' },
      { label: 'Subject', value: 'YG_2AYR5TVNJSOE (2020-07-25)' },
      { label: 'Diagnosis', value: 'Brain Metastasis (7-Mo Follow-Up)' },
      { label: 'Sequence', value: 'T1+C Post-Gd (0.9 mm iso, skull-stripped)' },
    ],
    reportText:
      'Treated right parieto-occipital brain metastasis, 7-month longitudinal follow-up with cavity collapse, slice 107.',
  },
  'fdg-petct-tumor': {
    caseId: 'fdg-petct-tumor',
    sourceCitation: 'TCIA autoPET',
    verifiedMetadata: [
      { label: 'Collection', value: 'FDG-PET-CT-Lesions (CC BY 4.0)' },
      { label: 'Demographics', value: '64y Female' },
      { label: 'Diagnosis', value: 'Lung cancer (FDG-avid)' },
      { label: 'Expert SEG', value: 'Manual FDG tumor mask' },
    ],
    reportText:
      'Malignant lung carcinoma, hypermetabolic 18F-FDG avid thoracic and nodal lesions.',
  },
  'mri-head-t1-mprage': {
    caseId: 'mri-head-t1-mprage',
    sourceCitation: 'NCI IDC (VS-MC-RC-044)',
    verifiedMetadata: [
      { label: 'Collection', value: 'Vestibular-Schwannoma-MC-RC' },
      { label: 'Diagnosis', value: 'Vestibular Schwannoma' },
      { label: 'Sequence', value: 'T1 MPRAGE post-Gd (1.0 mm iso)' },
    ],
    reportText:
      'Vestibular schwannoma, contrast-enhancing cerebellopontine angle / posterior fossa mass.',
  },
  'mri-head-t1-sag': {
    caseId: 'mri-head-t1-sag',
    sourceCitation: 'NCI IDC (VS-MC-RC-043)',
    verifiedMetadata: [
      { label: 'Collection', value: 'Vestibular-Schwannoma-MC-RC' },
      { label: 'Diagnosis', value: 'Vestibular Schwannoma' },
      { label: 'Sequence', value: '3D Sagittal T1 (0.98 mm iso)' },
    ],
    reportText:
      'Vestibular schwannoma, contrast-enhancing cerebellopontine angle / posterior fossa mass.',
  },
  'ct-whole-head-1mm': {
    caseId: 'ct-whole-head-1mm',
    sourceCitation: 'NCI GDC / CPTAC-CM (C3L-05554)',
    verifiedMetadata: [
      { label: 'Collection', value: 'CPTAC-CM (CC BY 4.0)' },
      { label: 'Diagnosis', value: 'Malignant melanoma (8720/3)' },
      { label: 'Stage', value: 'AJCC Stage IIC (pT4b NX M0)' },
      { label: 'Series', value: 'Head 1.0 mm CE CT' },
    ],
    reportText:
      'Cutaneous malignant melanoma Stage IIC staging head CT.',
  },
  'tcga-cv-5973': {
    caseId: 'tcga-cv-5973',
    sourceCitation: 'NCI GDC / TCGA-HNSC (TCGA-CV-5973)',
    verifiedMetadata: [
      { label: 'Collection', value: 'TCGA-HNSC (Live IDC)' },
      { label: 'Demographics', value: '62y' },
      { label: 'Diagnosis', value: 'Squamous cell carcinoma (G3)' },
      { label: 'Site / Stage', value: 'Tongue · Stage III (pT3 N1)' },
    ],
    reportText:
      'Oral tongue squamous cell carcinoma Grade G3, Stage III pT3 N1.',
  },
  'lung1-001': {
    caseId: 'lung1-001',
    sourceCitation: 'TCIA NSCLC-Radiomics (LUNG1-001)',
    verifiedMetadata: [
      { label: 'Collection', value: 'NSCLC-Radiomics (Live IDC)' },
      { label: 'Demographics', value: '79y Male' },
      { label: 'Histology', value: 'Large cell lung carcinoma' },
      { label: 'Stage', value: 'Stage IIIB (cT2 N3 M0)' },
    ],
    reportText:
      'Non-small cell lung carcinoma (large cell), Stage IIIB cT2 N3 M0.',
  },
  'pd-1-lung-00033': {
    caseId: 'pd-1-lung-00033',
    sourceCitation: 'NCI IDC (PD-1-Lung-00033)',
    verifiedMetadata: [
      { label: 'Collection', value: 'Anti-PD-1_Lung (Live IDC)' },
      { label: 'Diagnosis', value: 'NSCLC (immunotherapy cohort)' },
      { label: 'Modalities', value: 'CT + 18F-FDG PET + SEG' },
    ],
    reportText:
      'Hypermetabolic 18F-FDG avid non-small cell lung cancer.',
  },
  phantom: {
    caseId: 'phantom',
    sourceCitation: 'Synthetic Reference Phantom',
    verifiedMetadata: [
      { label: 'Type', value: 'Synthetic Reference Volume' },
      { label: 'Modalities', value: 'CT + FDG PET + 4 SEG lesions' },
      { label: 'Peak SUV', value: '11.8 SUVbw (simulated)' },
    ],
    reportText:
      'Right upper lobe primary lung mass (SUVmax 11.8) with nodal and contralateral lesions.',
  },
};

export function getShowcasePathologyReport(caseId: string | null): ShowcasePathologyRecord | null {
  if (!caseId) return null;
  return SHOWCASE_PATHOLOGY_REPORTS[caseId] ?? null;
}

export function parsePathologyReport(rawText: string): ParsedPathologyReport {
  const text = (rawText || '').trim();
  const lower = text.toLowerCase();

  // 1. Tumor histology / type
  let tumorType: PathologyTumorType = 'generic-mass';
  let histologyLabel = 'Focal Mass / Lesion';

  if (/\b(glioblastoma|gbm|astrocytoma|glioma|high[- ]grade glioma)\b/.test(lower)) {
    tumorType = 'glioblastoma';
    histologyLabel = 'Glioblastoma (GBM)';
  } else if (/\b(schwannoma|acoustic neuroma|vestibular)\b/.test(lower)) {
    tumorType = 'schwannoma';
    histologyLabel = 'Vestibular Schwannoma';
  } else if (/\b(meningioma)\b/.test(lower)) {
    tumorType = 'meningioma';
    histologyLabel = 'Meningioma';
  } else if (
    /\b(fdg|pet[- ]?ct|hypermetabolic|suv|lymphoma|melanoma)\b/.test(lower) &&
    !/\b(brain mri|post-gd t1|glioblastoma|schwannoma)\b/.test(lower)
  ) {
    tumorType = 'fdg-malignancy';
    if (/\blymphoma\b/.test(lower)) histologyLabel = 'FDG-Avid Lymphoma';
    else if (/\bmelanoma\b/.test(lower)) histologyLabel = 'Malignant Melanoma';
    else if (/\b(lung|nsclc|pulmonary)\b/.test(lower)) histologyLabel = 'FDG-Avid Lung Carcinoma';
    else histologyLabel = 'Hypermetabolic Malignancy';
  } else if (/\b(nsclc|non[- ]small cell|lung cancer|lung carcinoma|pulmonary neoplasm|lung mass|lung nodule|adenocarcinoma of lung|large cell carcinoma|squamous.*lung|pancoast)\b/.test(lower)) {
    tumorType = 'lung-carcinoma';
    if (/\blarge cell\b/.test(lower)) histologyLabel = 'NSCLC (Large Cell)';
    else if (/\badenocarcinoma\b/.test(lower)) histologyLabel = 'Lung Adenocarcinoma';
    else if (/\bsquamous\b/.test(lower)) histologyLabel = 'Lung Squamous Cell Ca';
    else histologyLabel = 'Lung Carcinoma (NSCLC)';
  } else if (/\b(tongue|oropharyn|laryn|head.*neck|hnsc|squamous cell)\b/.test(lower)) {
    tumorType = 'head-neck-scc';
    histologyLabel = 'Head & Neck SCC';
  } else if (/\b(metasta\w*|brain mets?\b|mets\b|secondary lesion)\b/.test(lower)) {
    tumorType = 'metastasis';
    histologyLabel = /\b(brain|cerebral|intracranial|pariet|occipit|frontal|temporal|cerebell)\b/.test(lower)
      ? 'Brain Metastasis'
      : 'Metastatic Lesion';
  }

  // 2. Laterality (explicit side mentions, avoiding "left/right" boilerplate unless anatomical)
  let laterality: PathologyLaterality = 'unspecified';
  const hasRight =
    /\b(right[- ]sided|right\s+(?:(?:anterior|posterior|superior|inferior|medial|lateral|deep|superficial|subcortical|cortical)\s+){0,2}(upper|middle|lower|apical|lung|lobe|frontal|parietal|temporal|occipital|parieto[- ]occipital|hemisphere|cerebral|cerebellar|cpa|iac|hilum|pleura|breast|kidney|neck|tongue))\b/.test(
      lower,
    );
  const hasLeft =
    /\b(left[- ]sided|left\s+(?:(?:anterior|posterior|superior|inferior|medial|lateral|deep|superficial|subcortical|cortical)\s+){0,2}(upper|middle|lower|apical|lung|lobe|frontal|parietal|temporal|occipital|parieto[- ]occipital|hemisphere|cerebral|cerebellar|cpa|iac|hilum|pleura|breast|kidney|neck|tongue))\b/.test(
      lower,
    );
  if (/\bbilateral\b/.test(lower) || (hasRight && hasLeft)) {
    laterality = 'bilateral';
  } else if (hasRight) {
    laterality = 'right';
  } else if (hasLeft) {
    laterality = 'left';
  } else if (/\b(midline|central|sellar|pineal|brainstem|pons)\b/.test(lower)) {
    laterality = 'midline';
  }

  // 3. Anatomic compartment / region prior
  let anatomicRegion: PathologyAnatomicRegion = 'unspecified';
  if (/\b(cpa|cerebellopontine|internal auditory|iac|vestibular|acoustic|posterior fossa|cerebell)\b/.test(lower)) {
    anatomicRegion = 'cpa-posterior-fossa';
  } else if (/\b(parieto[- ]?occipital|occipito[- ]?parietal)\b/.test(lower)) {
    anatomicRegion = 'parieto-occipital';
  } else if (/\bfrontal\b/.test(lower)) {
    anatomicRegion = 'frontal';
  } else if (/\btemporal\b/.test(lower)) {
    anatomicRegion = 'temporal';
  } else if (/\boccipital\b/.test(lower)) {
    anatomicRegion = 'occipital';
  } else if (/\bparietal\b/.test(lower)) {
    anatomicRegion = 'parietal';
  } else if (/\b(upper lobe|apical|apex|rul|lul|superior sulcus|pancoast)\b/.test(lower)) {
    anatomicRegion = 'upper-lung';
  } else if (/\b(lower lobe|basal|rll|lll)\b/.test(lower)) {
    anatomicRegion = 'lower-lung';
  } else if (/\b(middle lobe|lingula|rml|hilar|perihilar)\b/.test(lower)) {
    anatomicRegion = 'mid-lung';
  } else if (/\b(lung|pulmonary|nsclc|bronch|pleura)\b/.test(lower)) {
    anatomicRegion = 'lung-any';
  } else if (/\b(whole[- ]?body|thoracic|mediastin|lymph node|nodal|pet[- ]?ct)\b/.test(lower)) {
    anatomicRegion = 'thorax-wholebody';
  } else if (/\b(tongue|oral|pharyn|laryn|cervical|neck)\b/.test(lower)) {
    anatomicRegion = 'oral-neck';
  } else if (/\b(brain|cerebral|intracranial|intra[- ]axial|glioblastoma|gbm|meningioma)\b/.test(lower)) {
    anatomicRegion = 'brain-any';
  }

  // 4. Radiologic & pathologic signatures
  const signatures: PathologySignatures = {
    ringEnhancing: /\b(ring[- ]?enhanc\w*|rim[- ]?enhanc\w*)\b/.test(lower) || tumorType === 'glioblastoma',
    necroticCore:
      /\b(necro\w*|central hypointens\w*|cavit\w*|cystic)\b/.test(lower) || tumorType === 'glioblastoma',
    contrastEnhancing:
      /\b(enhanc\w*|post[- ]?gd|gadolinium|avid|contrast)\b/.test(lower) ||
      tumorType === 'glioblastoma' ||
      tumorType === 'schwannoma' ||
      tumorType === 'meningioma' ||
      tumorType === 'metastasis',
    solidLungMass:
      /\b(solid|pulmonary neoplasm|lung mass|lung nodule|spiculated|gtv)\b/.test(lower) ||
      tumorType === 'lung-carcinoma',
    hypermetabolicFdg:
      /\b(fdg|hypermetabolic|suv|pet[- ]?ct|metabolic)\b/.test(lower) ||
      tumorType === 'fdg-malignancy',
    cystic: /\b(cystic|cyst\w*)\b/.test(lower),
    calcified: /\b(calcif\w*)\b/.test(lower),
  };

  // 5. Stage, grade, biomarkers & expected lesion size
  const stageMatch = /\b((?:stage\s+)?(?:i{1,3}|iv)[abc]?)\b/i.exec(text);
  const tStageMatch = /\b([cp]?t([1-4])[abc]?)\b/i.exec(text);
  const gradeMatch = /\b((?:who\s+)?grade\s*(?:i{1,4}|[1-4])|g[1-4])\b/i.exec(text);

  const stage = stageMatch
    ? stageMatch[1].replace(/^stage\s+/i, 'Stage ').toUpperCase().replace(/^STAGE /, 'Stage ')
    : tStageMatch
      ? tStageMatch[1].toUpperCase()
      : null;
  const grade = gradeMatch ? gradeMatch[1].toUpperCase() : null;

  let expectedDiameterMm: number | null = null;
  const cmMatch = /~?\s*(\d+(?:\.\d+)?)\s*cm\b/i.exec(text);
  const mmMatch = /~?\s*(\d+(?:\.\d+)?)\s*mm\b/i.exec(text);
  if (cmMatch) {
    const cm = Number.parseFloat(cmMatch[1]);
    if (cm >= 0.4 && cm <= 25) expectedDiameterMm = Math.round(cm * 10);
  } else if (mmMatch) {
    const mm = Number.parseFloat(mmMatch[1]);
    if (mm >= 4 && mm <= 250) expectedDiameterMm = Math.round(mm);
  } else if (tStageMatch) {
    const tNum = Number(tStageMatch[2]);
    expectedDiameterMm = tNum === 1 ? 22 : tNum === 2 ? 40 : tNum === 3 ? 60 : 72;
  } else if (tumorType === 'glioblastoma') {
    expectedDiameterMm = 45;
  } else if (tumorType === 'schwannoma') {
    expectedDiameterMm = 20;
  }

  let sliceHint: number | null = null;
  const sliceMatch =
    /\b(?:slice|image|img|im|frame)\s*#?:?\s*(\d{1,4})\b/i.exec(text) ??
    /\bse(?:ries)?\s*\d+\s*[,/; ]+\s*im(?:age|g)?\s*#?:?\s*(\d{1,4})\b/i.exec(text);
  if (sliceMatch) {
    const parsedSlice = Number.parseInt(sliceMatch[1], 10);
    if (Number.isFinite(parsedSlice) && parsedSlice >= 1 && parsedSlice <= 4096) {
      sliceHint = parsedSlice;
    }
  }

  const biomarkers: string[] = [];
  if (/\bidh1?\s*[-:]?\s*wild\s*type\b/i.test(text)) biomarkers.push('IDH-WT');
  else if (/\bidh1?\s*[-:]?\s*mut/i.test(text)) biomarkers.push('IDH-Mut');
  if (/\bmgmt\s*[-:]?\s*methylated\b/i.test(text)) biomarkers.push('MGMT+');
  if (/\begfr\b/i.test(text)) biomarkers.push('EGFR');
  if (/\bkras\b/i.test(text)) biomarkers.push('KRAS');
  if (/\bbraf\b/i.test(text)) biomarkers.push('BRAF');
  if (/\bpd-?l1\b/i.test(text)) biomarkers.push('PD-L1');

  const evidenceChips: string[] = [histologyLabel];
  if (grade) evidenceChips.push(grade);
  if (stage) evidenceChips.push(stage);
  if (laterality !== 'unspecified') {
    evidenceChips.push(laterality.charAt(0).toUpperCase() + laterality.slice(1));
  }
  if (anatomicRegion !== 'unspecified' && anatomicRegion !== 'brain-any' && anatomicRegion !== 'lung-any') {
    const prettyRegion: Record<PathologyAnatomicRegion, string> = {
      frontal: 'Frontal Lobe',
      parietal: 'Parietal Lobe',
      temporal: 'Temporal Lobe',
      occipital: 'Occipital Lobe',
      'parieto-occipital': 'Parieto-Occipital',
      'cpa-posterior-fossa': 'CPA / Post. Fossa',
      'brain-any': 'Intracranial',
      'upper-lung': 'Upper Lobe',
      'mid-lung': 'Mid / Hilar Lung',
      'lower-lung': 'Lower Lobe',
      'lung-any': 'Lung Parenchyma',
      'thorax-wholebody': 'Whole-Body FDG',
      'oral-neck': 'Oral / Neck',
      unspecified: '',
    };
    if (prettyRegion[anatomicRegion]) evidenceChips.push(prettyRegion[anatomicRegion]);
  }
  if (expectedDiameterMm !== null) {
    evidenceChips.push(`~${(expectedDiameterMm / 10).toFixed(1)} cm`);
  }
  if (sliceHint !== null) {
    evidenceChips.push(`Slice ${sliceHint}`);
  }
  for (const bm of biomarkers.slice(0, 2)) {
    evidenceChips.push(bm);
  }

  return {
    rawText: text,
    tumorType,
    histologyLabel,
    laterality,
    anatomicRegion,
    signatures,
    expectedDiameterMm,
    sliceHint,
    stage,
    grade,
    biomarkers,
    evidenceChips,
  };
}
