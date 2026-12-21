import fs from 'node:fs';
import path from 'node:path';
import { unzipSync } from 'fflate';
import { describe, expect, it } from 'vitest';
import {
  getShowcasePathologyReport,
  parsePathologyReport,
} from '../src/ai/pathologyParser';
import { isolateTumorFromPathology } from '../src/ai/pathologyTumorSeg';
import { assembleVolumesFromBuffers } from '../src/ingest/dicomParser';

async function loadLocalSample(fileName: string) {
  const fullPath = path.resolve(process.cwd(), 'public/samples', fileName);
  if (!fs.existsSync(fullPath)) return null;
  const entries = unzipSync(fs.readFileSync(fullPath));
  const inputs = Object.entries(entries).map(([name, data]) => ({ fileName: name, data }));
  return assembleVolumesFromBuffers(inputs);
}

describe('Pathology Report Parser', () => {
  it('extracts structured histology, stage, laterality, site, and biomarkers from pathology text', () => {
    const gbm = parsePathologyReport(getShowcasePathologyReport('upenn-gbm')!.reportText);
    expect(gbm.tumorType).toBe('glioblastoma');
    expect(gbm.laterality).toBe('right');
    expect(gbm.anatomicRegion).toBe('parieto-occipital');
    expect(gbm.signatures.necroticCore).toBe(true);
    expect(gbm.signatures.ringEnhancing).toBe(true);
    expect(gbm.biomarkers).toContain('IDH-WT');
    expect(gbm.expectedDiameterMm).toBe(48);

    const nsclc = parsePathologyReport(getShowcasePathologyReport('nsclc-lung-tumor')!.reportText);
    expect(nsclc.tumorType).toBe('lung-carcinoma');
    expect(nsclc.laterality).toBe('right');
    expect(nsclc.anatomicRegion).toBe('upper-lung');
    expect(nsclc.stage).toBe('Stage IIIB');
    expect(nsclc.expectedDiameterMm).toBe(60);

    const vs = parsePathologyReport(getShowcasePathologyReport('mri-head-t1-mprage')!.reportText);
    expect(vs.tumorType).toBe('schwannoma');
    expect(vs.anatomicRegion).toBe('cpa-posterior-fossa');
    expect(vs.signatures.contrastEnhancing).toBe(true);

    const met = parsePathologyReport(getShowcasePathologyReport('yale-mets-baseline')!.reportText);
    expect(met.tumorType).toBe('metastasis');
    expect(met.laterality).toBe('right');
    expect(met.anatomicRegion).toBe('parieto-occipital');
    expect(met.signatures.ringEnhancing).toBe(true);
    expect(met.signatures.necroticCore).toBe(true);
    expect(met.sliceHint).toBe(107);
  });
});

describe('3D Pathology-Guided Tumor Isolation on Real Clinical Scans', () => {
  const hasNsclc = fs.existsSync(path.resolve(process.cwd(), 'public/samples/nsclc_lung_tumor_seg.zip'));
  const hasGbm = fs.existsSync(path.resolve(process.cwd(), 'public/samples/upenn_gbm_t1gd.zip'));
  const hasPetCt = fs.existsSync(path.resolve(process.cwd(), 'public/samples/fdg_petct_tumor.zip'));
  const hasVs = fs.existsSync(path.resolve(process.cwd(), 'public/samples/mri_head_t1_mprage.zip'));
  const hasYaleMets = fs.existsSync(path.resolve(process.cwd(), 'public/samples/yale_brain_mets_baseline.zip'));

  it.skipIf(!hasNsclc)(
    'isolates primary lung tumor on NSCLC LUNG1-048 CT blindly and validates against expert GTV-1',
    async () => {
      const study = (await loadLocalSample('nsclc_lung_tumor_seg.zip'))!;
      const ct = study.volumes.find((v) => v.modality === 'CT')!;
      const expertSeg = study.volumes.find((v) => v.modality === 'SEG')!;
      const report = getShowcasePathologyReport('nsclc-lung-tumor')!.reportText;

      const res = await isolateTumorFromPathology({
        primaryVolume: ct,
        petVolume: null,
        existingAnatomySeg: null,
        expertSeg,
        reportText: report,
      });

      expect(res.stats.lesionCount).toBe(1);
      expect(res.stats.tumorVolumeMl).toBeGreaterThan(5);
      expect(res.stats.expertValidation).toBeDefined();
      expect(res.stats.expertValidation!.dice).toBeGreaterThan(0.25);
    },
    60_000,
  );

  it.skipIf(!hasPetCt)(
    'isolates FDG-avid lung cancer on autoPET PETCT_b899150306 and validates against expert SEG',
    async () => {
      const study = (await loadLocalSample('fdg_petct_tumor.zip'))!;
      const ct = study.volumes.find((v) => v.modality === 'CT')!;
      const pet = study.volumes.find((v) => v.modality === 'PT')!;
      const expertSeg = study.volumes.find((v) => v.modality === 'SEG')!;
      const report = getShowcasePathologyReport('fdg-petct-tumor')!.reportText;

      const res = await isolateTumorFromPathology({
        primaryVolume: ct,
        petVolume: pet,
        existingAnatomySeg: null,
        expertSeg,
        reportText: report,
      });

      expect(res.stats.lesionCount).toBeGreaterThanOrEqual(1);
      expect(res.stats.peakSuv).toBeGreaterThan(4.0);
      expect(res.stats.expertValidation).toBeDefined();
      expect(res.stats.expertValidation!.dice).toBeGreaterThan(0.35);
    },
    60_000,
  );

  it.skipIf(!hasGbm)(
    'isolates right parieto-occipital glioblastoma on UPENN-GBM-00009 T1-Gd MRI',
    async () => {
      const study = (await loadLocalSample('upenn_gbm_t1gd.zip'))!;
      const mr = study.volumes.find((v) => v.modality === 'MR')!;
      const report = getShowcasePathologyReport('upenn-gbm')!.reportText;

      const res = await isolateTumorFromPathology({
        primaryVolume: mr,
        petVolume: null,
        existingAnatomySeg: null,
        expertSeg: null,
        reportText: report,
      });

      expect(res.stats.lesionCount).toBe(1);
      expect(res.stats.tumorVolumeMl).toBeGreaterThan(3);
      expect(res.stats.tumorVolumeMl).toBeLessThan(180);
    },
    60_000,
  );

  it.skipIf(!hasVs)(
    'isolates CPA vestibular schwannoma on VS-MC-RC-044 post-Gd T1 MPRAGE',
    async () => {
      const study = (await loadLocalSample('mri_head_t1_mprage.zip'))!;
      const mr = study.volumes.find((v) => v.modality === 'MR')!;
      const report = getShowcasePathologyReport('mri-head-t1-mprage')!.reportText;

      const res = await isolateTumorFromPathology({
        primaryVolume: mr,
        petVolume: null,
        existingAnatomySeg: null,
        expertSeg: null,
        reportText: report,
      });

      expect(res.stats.lesionCount).toBe(1);
      expect(res.stats.tumorVolumeMl).toBeGreaterThan(0.3);
      expect(res.stats.tumorVolumeMl).toBeLessThan(60);
    },
    60_000,
  );

  it.skipIf(!hasYaleMets)(
    'isolates right parieto-occipital ring-enhancing metastasis on skull-stripped Yale-Brain-Mets baseline',
    async () => {
      const study = (await loadLocalSample('yale_brain_mets_baseline.zip'))!;
      const mr = study.volumes.find((v) => v.modality === 'MR')!;
      const report = getShowcasePathologyReport('yale-mets-baseline')!.reportText;

      const res = await isolateTumorFromPathology({
        primaryVolume: mr,
        petVolume: null,
        existingAnatomySeg: null,
        expertSeg: null,
        reportText: report,
      });

      const dims = mr.geometry.dimensions;
      const slice1 = Math.round(res.stats.centroidUvw[2] * (dims[2] - 1)) + 1;
      expect(res.stats.lesionCount).toBe(1);
      expect(res.stats.tumorVolumeMl).toBeGreaterThan(1.5);
      expect(res.stats.tumorVolumeMl).toBeLessThan(15);
      expect(res.stats.centroidUvw[0]).toBeLessThan(0.45);
      expect(res.stats.centroidUvw[1]).toBeGreaterThan(0.58);
      expect(slice1).toBeGreaterThanOrEqual(100);
      expect(slice1).toBeLessThanOrEqual(116);
    },
    60_000,
  );
});
