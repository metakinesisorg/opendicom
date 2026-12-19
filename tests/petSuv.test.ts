import { describe, expect, it } from 'vitest';
import {
  computeJanmahasatianLbmKg,
  computePetSuvFactor,
  F18_HALF_LIFE_SEC,
  parseDicomTimeToSeconds,
} from '../src/ingest/petSuv';

describe('PET QIBA SUV Calibration', () => {
  it('parses DICOM TM strings with fractional seconds', () => {
    expect(parseDicomTimeToSeconds('110200.000000')).toBeCloseTo(11 * 3600 + 120, 6);
    expect(parseDicomTimeToSeconds('120912')).toBe(12 * 3600 + 9 * 60 + 12);
    expect(parseDicomTimeToSeconds('250000')).toBeNull();
    expect(parseDicomTimeToSeconds('')).toBeNull();
  });

  it('computes accurate F-18 decay-corrected SUVbw for BQML (autoPET parameters)', () => {
    const res = computePetSuvFactor(
      {
        units: 'BQML',
        patientWeightKg: 33,
        patientHeightM: 1.45,
        radionuclideTotalDoseBq: 150_000_000,
        radionuclideHalfLifeSec: F18_HALF_LIFE_SEC,
        radiopharmaceuticalStartTime: '110200',
        seriesTime: '120912',
        decayCorrection: 'START',
      },
      1,
      0,
    );

    const elapsedSec = 67 * 60 + 12; // 4032s
    const expectedDecay = Math.pow(2, -elapsedSec / F18_HALF_LIFE_SEC);
    const expectedFactor = (33 * 1000) / (150_000_000 * expectedDecay);

    expect(res.suvType).toBe('SUVbw');
    expect(res.decayFactor).toBeCloseTo(expectedDecay, 5);
    expect(res.suvFactor).toBeCloseTo(expectedFactor, 7);
    expect(res.warning).toBeUndefined();
  });

  it('falls back to 70 kg with a warning when patient weight is missing', () => {
    const res = computePetSuvFactor(
      {
        units: 'BQML',
        radionuclideTotalDoseBq: 300_000_000,
        radionuclideHalfLifeSec: F18_HALF_LIFE_SEC,
        radiopharmaceuticalStartTime: '100000',
        seriesTime: '110000',
        decayCorrection: 'START',
      },
      1,
      0,
    );
    expect(res.patientWeightKg).toBe(70);
    expect(res.warning).toBeTruthy();
  });

  it('computes Janmahasatian lean body mass accurately for male and female', () => {
    const male = computeJanmahasatianLbmKg(80, 1.8, 'M');
    const female = computeJanmahasatianLbmKg(65, 1.65, 'F');
    expect(male).toBeGreaterThan(55);
    expect(male).toBeLessThan(68);
    expect(female).toBeGreaterThan(38);
    expect(female).toBeLessThan(48);
  });
});
