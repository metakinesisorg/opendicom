import { describe, expect, it } from 'vitest';
import { buildVolumeGeometry } from '../src/core/math';
import type { VolumeData } from '../src/core/types';
import { refineThickSliceVolume } from '../src/ingest/thickSliceRefine';

function makeRampVolume(
  modality: 'CT' | 'SEG',
  dims: [number, number, number],
  spacing: [number, number, number],
): VolumeData {
  const [nx, ny, nz] = dims;
  const scalars = modality === 'SEG' ? new Uint8Array(nx * ny * nz) : new Float32Array(nx * ny * nz);
  for (let z = 0; z < nz; z++) {
    const val = z < nz / 2 ? -1000 : 1000; // sharp step edge to verify zero overshoot ringing
    scalars.fill(modality === 'SEG' ? (z % 2) : val, z * nx * ny, (z + 1) * nx * ny);
  }
  return {
    id: 'test-vol',
    label: 'Test',
    modality,
    studyInstanceUID: '1.2',
    seriesInstanceUID: '1.2.3',
    studyDate: '20260101',
    patientName: 'TEST',
    patientId: '1',
    geometry: buildVolumeGeometry(dims, spacing, [0, 0, -100], [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    scalars,
    scalarMin: -1000,
    scalarMax: 1000,
    defaultWindowCenter: 40,
    defaultWindowWidth: 400,
    sliceCount: nz,
    loadTimeMs: 1,
    transferSyntaxSummary: '1.2.840.10008.1.2.1',
  };
}

describe('Edge-Preserving Cubic Thick-Slice Refinement', () => {
  it('refines 3mm thick-slice CT 2x in Z without Gibbs overshoot and preserves physical extent', () => {
    const vol = makeRampVolume('CT', [8, 8, 16], [1.0, 1.0, 3.0]);
    const refined = refineThickSliceVolume(vol);

    expect(refined.geometry.dimensions).toEqual([8, 8, 31]);
    expect(refined.geometry.spacingMm[2]).toBeCloseTo(1.5, 5);
    // Physical Z span: (16-1)*3.0 = 45mm === (31-1)*1.5 = 45mm
    expect((refined.geometry.dimensions[2] - 1) * refined.geometry.spacingMm[2]).toBeCloseTo(45, 5);

    // Strictly monotonic clamped: no value may overshoot [-1000, 1000]
    for (let i = 0; i < refined.scalars.length; i++) {
      expect(refined.scalars[i]).toBeGreaterThanOrEqual(-1000);
      expect(refined.scalars[i]).toBeLessThanOrEqual(1000);
    }
  });

  it('is a zero-cost no-op on isotropic scans and SEG volumes', () => {
    const iso = makeRampVolume('CT', [8, 8, 16], [1.0, 1.0, 1.0]);
    expect(refineThickSliceVolume(iso)).toBe(iso);

    const seg = makeRampVolume('SEG', [8, 8, 16], [1.0, 1.0, 3.0]);
    expect(refineThickSliceVolume(seg)).toBe(seg);
  });
});
