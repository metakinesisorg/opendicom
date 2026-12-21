/**
 * Configurable deployment, branding, showcase catalog, and asset resolution
 * for Kinesis DICOM. Override via Vite environment variables:
 *   VITE_BRAND_NAME, VITE_ASSET_BASE_URL, VITE_DEFAULT_DICOMWEB_URL
 */

import type { CutawayMode } from './core/types';

const env = (import.meta as unknown as { env?: Record<string, string | undefined> }).env ?? {};

export const APP_CONFIG = {
  brandName: (env.VITE_BRAND_NAME || 'Kinesis').trim(),
  assetBaseUrl: (env.VITE_ASSET_BASE_URL || '').trim(),
  defaultDicomWebUrl: (
    env.VITE_DEFAULT_DICOMWEB_URL ||
    'https://d14fa38qiwhyfd.cloudfront.net/dicomweb'
  ).trim(),
  repoUrl: 'https://github.com/metakinesisorg/opendicom',
} as const;

export interface LocalZipShowcaseDef {
  id: string;
  fileName: string;
  title: string;
  subtitle: string;
  badge: string;
  preset: string;
  cutaway: CutawayMode;
}

export interface DicomWebShowcaseDef {
  id: string;
  label: string;
  description: string;
  studyInstanceUID: string;
  modalities: string[];
}

export const LOCAL_ZIP_SHOWCASES: readonly LocalZipShowcaseDef[] = [
  {
    id: 'upenn-gbm',
    fileName: 'upenn_gbm_t1gd.zip',
    title: 'Glioblastoma Brain Tumor MRI Post-Gd (UPENN-GBM)',
    subtitle: 'UPENN-GBM-00009: 192 slices (1.0mm T1 stealth-post glioblastoma, CC BY 4.0)',
    badge: 'GBM MRI',
    preset: 'mr-brain-cortex',
    cutaway: 'none',
  },
  {
    id: 'yale-mets-baseline',
    fileName: 'yale_brain_mets_baseline.zip',
    title: 'Brain Metastasis MRI Baseline (Yale-Brain-Mets)',
    subtitle: 'YG_2AYR5TVNJSOE (2019-12-20): 208 slices, 0.9mm iso T1-Gd ring-enhancing met (CC BY 4.0)',
    badge: 'METS MRI',
    preset: 'mr-brain-cortex',
    cutaway: 'none',
  },
  {
    id: 'yale-mets-followup',
    fileName: 'yale_brain_mets_followup.zip',
    title: 'Brain Metastasis MRI 7-Mo Follow-Up (Yale-Brain-Mets)',
    subtitle: 'YG_2AYR5TVNJSOE (2020-07-25): 208 slices, 0.9mm iso T1-Gd longitudinal response (CC BY 4.0)',
    badge: 'METS F/U',
    preset: 'mr-brain-cortex',
    cutaway: 'none',
  },
  {
    id: 'nsclc-lung-tumor',
    fileName: 'nsclc_lung_tumor_seg.zip',
    title: 'Lung Tumor CT + Expert DICOM-SEG (NSCLC)',
    subtitle: 'LUNG1-048: 135 CT slices + GTV-1 neoplasm, lungs & spinal cord (CC BY 3.0)',
    badge: 'TUMOR CT+SEG',
    preset: 'ct-soft-tissue-mauve',
    cutaway: 'none',
  },
  {
    id: 'fdg-petct-tumor',
    fileName: 'fdg_petct_tumor.zip',
    title: 'Clinical 18F-FDG PET-CT Lung Cancer + SEG (autoPET)',
    subtitle: 'PETCT_b899150306: 290 CT + 242 SUVbw PET + expert tumor SEG (CC BY 4.0)',
    badge: 'PET-CT+SEG',
    preset: 'ct-soft-tissue-mauve',
    cutaway: 'none',
  },
  {
    id: 'ct-whole-head-1mm',
    fileName: 'ct_whole_head_1mm.zip',
    title: 'Whole-Head Cranial CT 1.0mm CE (IDC)',
    subtitle: 'CPTAC-CM C3L-05554: 219 slices (512x512, 0.4mm in-plane, CC BY 4.0)',
    badge: 'HEAD CT',
    preset: 'ct-cinematic-thorax',
    cutaway: 'none',
  },
  {
    id: 'mri-head-t1-mprage',
    fileName: 'mri_head_t1_mprage.zip',
    title: 'Vestibular Schwannoma Brain MRI T1 MPRAGE (IDC)',
    subtitle: 'VS-MC-RC-044: 176 slices (1.0mm isotropic post-Gd tumor, CC BY 4.0)',
    badge: 'TUMOR MRI',
    preset: 'mr-whole-head',
    cutaway: 'none',
  },
  {
    id: 'mri-head-t1-sag',
    fileName: 'mri_head_t1_sag_iso.zip',
    title: 'Vestibular Schwannoma MRI 3D Sagittal (IDC)',
    subtitle: 'VS-MC-RC-043: 176 slices (256x256, 0.98mm iso post-Gd, CC BY 4.0)',
    badge: '3D MRI',
    preset: 'mr-whole-head',
    cutaway: 'none',
  },
  {
    id: 'mra-head-neck',
    fileName: 'mra_head_neck.zip',
    title: 'Whole-Head & Neck MRA Vessels (PCIR)',
    subtitle: 'MR Angiography of carotid & cerebral vasculature (16 MB ZIP)',
    badge: 'HEAD MRA',
    preset: 'mr-angio-vessels',
    cutaway: 'none',
  },
  {
    id: 'cta-head-neck',
    fileName: 'cta_head_neck.zip',
    title: 'CTA Head & Neck (295-Slice Clinical)',
    subtitle: '295 extensionless slices (512x512x295) contrast angiography',
    badge: '295-SLICE CTA',
    preset: 'ct-cta-vascular',
    cutaway: 'none',
  },
];

export const DICOMWEB_SHOWCASES: readonly DicomWebShowcaseDef[] = [
  {
    id: 'lung1-001',
    label: 'LUNG1-001',
    description: 'NSCLC-Radiomics: planning CT with expert thoracic tumor contours',
    studyInstanceUID: '1.3.6.1.4.1.32722.99.99.239341353911714368772597187099978969331',
    modalities: ['CT', 'SEG'],
  },
  {
    id: 'tcga-cv-5973',
    label: 'TCGA-CV-5973',
    description: 'TCGA Head & Neck: contrast-enhanced neck CT',
    studyInstanceUID: '1.3.6.1.4.1.14519.5.2.1.1706.4009.192455081946878476141947586891',
    modalities: ['CT'],
  },
  {
    id: 'pd-1-lung-00033',
    label: 'PD-1-Lung-00033',
    description: 'Anti-PD-1 lung cancer: PET/CT with AI FDG tumor segmentation',
    studyInstanceUID: '1.3.6.1.4.1.14519.5.2.1.3098.5025.285242291560760827564488897577',
    modalities: ['CT', 'PT', 'SEG'],
  },
];

function joinBase(base: string, relativePath: string): string {
  const cleanRel = relativePath.replace(/^\/+/, '');
  if (base) {
    const normalizedBase = base.endsWith('/') ? base : `${base}/`;
    return `${normalizedBase}${cleanRel}`;
  }
  if (typeof document !== 'undefined' && document.baseURI) {
    return new URL(cleanRel, document.baseURI).href;
  }
  return `./${cleanRel}`;
}

export function resolveSampleUrl(fileName: string): string {
  return joinBase(APP_CONFIG.assetBaseUrl, `samples/${fileName}`);
}

export function resolveModelUrl(fileName: string): string {
  return joinBase(APP_CONFIG.assetBaseUrl, `models/${fileName}`);
}
