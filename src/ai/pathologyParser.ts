/**
 * Zero-Cloud Clinical Pathology & Radiology Report Parser + Verified TCIA/GDC Case Reports.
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
  stage: string | null;
  grade: string | null;
  biomarkers: string[];
  evidenceChips: string[];
}

export interface ShowcasePathologyRecord {
  caseId: string;
  sourceCitation: string;
  reportText: string;
}

/**
 * Authentic clinical/pathology records sourced from TCIA & NCI GDC metadata for
 * every included free clinical showcase scan.
 */
export const SHOWCASE_PATHOLOGY_REPORTS: Record<string, ShowcasePathologyRecord> = {
  'nsclc-lung-tumor': {
    caseId: 'nsclc-lung-tumor',
    sourceCitation: 'TCIA NSCLC-Radiomics Clinical v3 (LUNG1-048)',
    reportText: [
      'CASE: LUNG1-048 (65yo Female) | Source: TCIA NSCLC-Radiomics',
      'DIAGNOSIS: Non-small cell lung carcinoma, large cell carcinoma.',
      'STAGE: Clinical Stage IIIB (cT4 N0 M0). Overall survival: 4,328 days.',
      'SITE & MORPHOLOGY: Right upper lobe / apical solid primary pulmonary neoplasm (~6.0 cm) abutting superior pleura.',
    ].join('\n'),
  },
  'upenn-gbm': {
    caseId: 'upenn-gbm',
    sourceCitation: 'TCIA UPENN-GBM Clinical Info v2.1 (UPENN-GBM-00009)',
    reportText: [
      'CASE: UPENN-GBM-00009 (69yo Male) | Source: TCIA UPENN-GBM',
      'DIAGNOSIS: Glioblastoma, WHO Grade IV (de novo).',
      'MOLECULAR: IDH1 Wildtype. Gross total resection >90%; survival: 561 days.',
      'SITE & MORPHOLOGY: Right parieto-occipital intra-axial cerebral mass (~4.8 cm) with central necrotic core, ring contrast enhancement, and surrounding peritumoral infiltration on post-Gd T1 MRI.',
    ].join('\n'),
  },
  'fdg-petct-tumor': {
    caseId: 'fdg-petct-tumor',
    sourceCitation: 'TCIA FDG-PET-CT-Lesions / autoPET (PETCT_b899150306)',
    reportText: [
      'CASE: PETCT_b899150306 (64yo Female) | Source: TCIA autoPET',
      'DIAGNOSIS: Malignant lung carcinoma with hypermetabolic 18F-FDG avid primary and nodal/metastatic tumor burden.',
      'SITE & MORPHOLOGY: Thoracic and whole-body FDG-avid hypermetabolic malignant lesions (suppress physiological brain and urinary bladder activity).',
    ].join('\n'),
  },
  'mri-head-t1-mprage': {
    caseId: 'mri-head-t1-mprage',
    sourceCitation: 'NCI IDC Vestibular-Schwannoma-MC-RC (VS-MC-RC-044)',
    reportText: [
      'CASE: VS-MC-RC-044 | Source: NCI IDC Vestibular-Schwannoma-MC-RC',
      'DIAGNOSIS: Sporadic Vestibular Schwannoma (acoustic neuroma), WHO Grade I.',
      'SITE & MORPHOLOGY: Contrast-enhancing posterior fossa / cerebellopontine angle (CPA) extra-axial tumor along the internal auditory canal on post-Gd T1 MPRAGE.',
    ].join('\n'),
  },
  'mri-head-t1-sag': {
    caseId: 'mri-head-t1-sag',
    sourceCitation: 'NCI IDC Vestibular-Schwannoma-MC-RC (VS-MC-RC-043)',
    reportText: [
      'CASE: VS-MC-RC-043 | Source: NCI IDC Vestibular-Schwannoma-MC-RC',
      'DIAGNOSIS: Sporadic Vestibular Schwannoma (acoustic neuroma), WHO Grade I.',
      'SITE & MORPHOLOGY: Contrast-enhancing cerebellopontine angle (CPA) / posterior fossa mass on 3D sagittal T1 MRI.',
    ].join('\n'),
  },
  'ct-whole-head-1mm': {
    caseId: 'ct-whole-head-1mm',
    sourceCitation: 'NCI GDC / CPTAC-CM (C3L-05554)',
    reportText: [
      'CASE: C3L-05554 | Source: NCI GDC CPTAC-CM',
      'DIAGNOSIS: Malignant melanoma, NOS (ICD-O 8720/3), AJCC Stage IIC (pT4b NX M0).',
      'SITE & MORPHOLOGY: Cutaneous melanoma staging contrast-enhanced cranial CT survey for focal enhancing intracranial or calvarial lesions.',
    ].join('\n'),
  },
  'tcga-cv-5973': {
    caseId: 'tcga-cv-5973',
    sourceCitation: 'NCI GDC / TCGA-HNSC (TCGA-CV-5973)',
    reportText: [
      'CASE: TCGA-CV-5973 (62yo) | Source: NCI GDC TCGA-HNSC',
      'DIAGNOSIS: Squamous cell carcinoma, NOS (ICD-O 8070/3), Grade G3.',
      'STAGE: AJCC Stage III (pT3 N1).',
      'SITE & MORPHOLOGY: Primary oral tongue / head & neck squamous cell carcinoma with cervical lymphadenopathy.',
    ].join('\n'),
  },
  'lung1-001': {
    caseId: 'lung1-001',
    sourceCitation: 'TCIA NSCLC-Radiomics Clinical v3 (LUNG1-001)',
    reportText: [
      'CASE: LUNG1-001 (79yo Male) | Source: TCIA NSCLC-Radiomics',
      'DIAGNOSIS: Non-small cell lung carcinoma, large cell carcinoma.',
      'STAGE: Clinical Stage IIIB (cT2 N3 M0).',
      'SITE & MORPHOLOGY: Solid primary pulmonary neoplasm with hilar/mediastinal nodal involvement.',
    ].join('\n'),
  },
  'pd-1-lung-00033': {
    caseId: 'pd-1-lung-00033',
    sourceCitation: 'NCI IDC Anti-PD-1_Lung (PD-1-Lung-00033)',
    reportText: [
      'CASE: PD-1-Lung-00033 | Source: NCI IDC Anti-PD-1_Lung',
      'DIAGNOSIS: Non-small cell lung cancer (immunotherapy cohort), hypermetabolic FDG-avid thoracic tumor.',
      'SITE & MORPHOLOGY: Hypermetabolic primary pulmonary mass on 18F-FDG PET-CT.',
    ].join('\n'),
  },
  phantom: {
    caseId: 'phantom',
    sourceCitation: 'Kinesis Reference Thoracic Oncology Phantom',
    reportText: [
      'CASE: Thoracic Oncology PET-CT Reference Phantom',
      'DIAGNOSIS: Right upper lobe primary lung adenocarcinoma (SUVmax 11.8) with hilar nodal and contralateral metastases.',
      'SITE & MORPHOLOGY: Solid right upper lobe FDG-avid hypermetabolic tumor mass (~3.2 cm) + metastatic foci.',
    ].join('\n'),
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
  } else if (/\b(metasta|secondary lesion)\b/.test(lower)) {
    tumorType = 'metastasis';
    histologyLabel = 'Metastatic Lesion';
  }

  // 2. Laterality (explicit side mentions, avoiding "left/right" boilerplate unless anatomical)
  let laterality: PathologyLaterality = 'unspecified';
  const hasRight = /\b(right[- ]sided|right\s+(upper|middle|lower|apical|lung|lobe|frontal|parietal|temporal|occipital|parieto[- ]occipital|hemisphere|cerebral|cerebellar|cpa|iac|hilum|pleura|breast|kidney|neck|tongue))\b/.test(
    lower,
  );
  const hasLeft = /\b(left[- ]sided|left\s+(upper|middle|lower|apical|lung|lobe|frontal|parietal|temporal|occipital|parieto[- ]occipital|hemisphere|cerebral|cerebellar|cpa|iac|hilum|pleura|breast|kidney|neck|tongue))\b/.test(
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
    ringEnhancing: /\b(ring[- ]?enhanc|rim[- ]?enhanc)\b/.test(lower) || tumorType === 'glioblastoma',
    necroticCore: /\b(necro|central hypointens|cavit)\b/.test(lower) || tumorType === 'glioblastoma',
    contrastEnhancing:
      /\b(enhanc|post[- ]?gd|gadolinium|avid|contrast)\b/.test(lower) ||
      tumorType === 'glioblastoma' ||
      tumorType === 'schwannoma' ||
      tumorType === 'meningioma',
    solidLungMass:
      /\b(solid|pulmonary neoplasm|lung mass|lung nodule|spiculated|gtv)\b/.test(lower) ||
      tumorType === 'lung-carcinoma',
    hypermetabolicFdg:
      /\b(fdg|hypermetabolic|suv|pet[- ]?ct|metabolic)\b/.test(lower) ||
      tumorType === 'fdg-malignancy',
    cystic: /\b(cystic|cyst)\b/.test(lower),
    calcified: /\b(calcif)\b/.test(lower),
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
    stage,
    grade,
    biomarkers,
    evidenceChips,
  };
}
