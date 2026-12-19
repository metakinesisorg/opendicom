import { describe, expect, it } from 'vitest';
import { computeSegmentVolumetrics } from '../src/ai/volumetrics';
import { buildVolumeGeometry } from '../src/core/math';
import type { VolumeData } from '../src/core/types';

function makeMockVolume(
  modality: 'CT' | 'PT' | 'SEG',
  dims: [number, number, number],
  spacing: [number, number, number],
  scalars: Float32Array | Uint8Array,
): VolumeData {
  return {
    id: `mock-${modality}`,
    label: modality,
    modality,
    studyInstanceUID: '1.2.3',
    seriesInstanceUID: `1.2.3.${modality}`,
    studyDate: '20260101',
    patientName: 'TEST',
    patientId: '001',
    geometry: buildVolumeGeometry(dims, spacing, [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    scalars,
    scalarMin: 0,
    scalarMax: 100,
    defaultWindowCenter: 40,
    defaultWindowWidth: 400,
    sliceCount: dims[2],
    loadTimeMs: 1,
    transferSyntaxSummary: '1.2.840.10008.1.2.1',
  };
}

describe('Clinical Quantitative Volumetrics', () => {
  it('computes exact volume (mL), max axis (mm), mean HU, SUVmax, SUVmean, and TLG', () => {
    const dims: [number, number, number] = [10, 10, 10];
    const spacing: [number, number, number] = [2, 2, 2]; // 8 mm^3 per voxel = 0.008 mL
    const segData = new Uint8Array(1000);
    const ctData = new Float32Array(1000).fill(-500);
    const petData = new Float32Array(1000).fill(0.5);

    // 5x5x5 cube = 125 voxels = 1000 mm^3 = 1.000 mL, max axis = 10 mm
    for (let z = 2; z < 7; z++) {
      for (let y = 2; y < 7; y++) {
        for (let x = 2; x < 7; x++) {
          const i = x + y * 10 + z * 100;
          segData[i] = 1;
          ctData[i] = 45;
          petData[i] = x === 4 && y === 4 && z === 4 ? 12.0 : 4.0;
        }
      }
    }

    const seg = makeMockVolume('SEG', dims, spacing, segData);
    const ct = makeMockVolume('CT', dims, spacing, ctData);
    const pet = makeMockVolume('PT', dims, spacing, petData);

    const stats = computeSegmentVolumetrics(seg, ct, pet).get(1)!;
    expect(stats.voxelCount).toBe(125);
    expect(stats.volumeMl).toBeCloseTo(1.0, 5);
    expect(stats.maxAxisMm).toBeCloseTo(10.0, 5);
    expect(stats.meanScalar).toBeCloseTo(45.0, 5);
    expect(stats.suvMax).toBeCloseTo(12.0, 5);
    expect(stats.suvMean).toBeCloseTo((124 * 4.0 + 12.0) / 125, 4);
    expect(stats.tlg).toBeCloseTo(stats.volumeMl * stats.suvMean!, 4);
  });

  it('samples CT HU accurately via world-space mapping when CT has different Z resolution than SEG', () => {
    const segData = new Uint8Array(8 * 8 * 4).fill(0);
    segData[3 + 3 * 8 + 1 * 64] = 1;
    const ctData = new Float32Array(8 * 8 * 8).fill(62);

    const seg = makeMockVolume('SEG', [8, 8, 4], [1, 1, 2], segData);
    const ct = makeMockVolume('CT', [8, 8, 8], [1, 1, 1], ctData);

    const stats = computeSegmentVolumetrics(seg, ct, null).get(1)!;
    expect(stats.meanScalar).toBeCloseTo(62, 4);
  });
});
