import { describe, expect, it } from 'vitest';
import { segmentLesionFromSeed } from '../src/ai/seedLesionSeg';
import { buildVolumeGeometry } from '../src/core/math';
import type { VolumeData } from '../src/core/types';

function makeEllipsoidCtVolume(): VolumeData {
  // 48x48x32 CT volume at 2x2x2 mm spacing -> physical 96x96x64 mm
  // Lung air background (-850 HU) with a solid 40x24x20 mm ellipsoid tumor (+45 HU) at center
  const dims: [number, number, number] = [48, 48, 32];
  const spacing: [number, number, number] = [2, 2, 2];
  const scalars = new Float32Array(48 * 48 * 32).fill(-850);

  for (let z = 0; z < 32; z++) {
    for (let y = 0; y < 48; y++) {
      for (let x = 0; x < 48; x++) {
        const dx = (x - 24) * 2;
        const dy = (y - 24) * 2;
        const dz = (z - 16) * 2;
        // Semi-axes: rx=20mm (40mm long), ry=12mm (24mm short), rz=10mm
        const ell = (dx * dx) / (20 * 20) + (dy * dy) / (12 * 12) + (dz * dz) / (10 * 10);
        if (ell <= 1.0) {
          scalars[x + y * 48 + z * 48 * 48] = 45;
        }
      }
    }
  }

  return {
    id: 'mock-ct-ellipsoid',
    label: 'Mock CT',
    modality: 'CT',
    studyInstanceUID: '1.2.3',
    seriesInstanceUID: '1.2.3.1',
    studyDate: '20260101',
    patientName: 'TEST',
    patientId: '001',
    geometry: buildVolumeGeometry(dims, spacing, [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]),
    scalars,
    scalarMin: -850,
    scalarMax: 45,
    defaultWindowCenter: -500,
    defaultWindowWidth: 1500,
    sliceCount: 32,
    loadTimeMs: 1,
    transferSyntaxSummary: '1.2.840.10008.1.2.1',
  };
}

describe('1-Click Seeded 3D Lesion Isolation & Axial RECIST 1.1', () => {
  it('segments a 40x24x20 mm solid CT ellipsoid from a single interior click and measures accurate axial RECIST 1.1', () => {
    const ct = makeEllipsoidCtVolume();
    const res = segmentLesionFromSeed({
      primaryVolume: ct,
      petVolume: null,
      seedUvw: [0.5, 0.5, 0.5],
    });

    expect(res.mode).toBe('ct-hu');
    // Exact ellipsoid volume = (4/3)*pi*20*12*10 mm^3 = 10.05 mL
    expect(res.volumeMl).toBeGreaterThan(8.5);
    expect(res.volumeMl).toBeLessThan(11.5);
    // Exact axial RECIST: long ~40 mm, perpendicular short ~24 mm
    expect(res.recistLongMm).toBeGreaterThan(37);
    expect(res.recistLongMm).toBeLessThan(43);
    expect(res.recistShortMm).toBeGreaterThan(21);
    expect(res.recistShortMm).toBeLessThan(27);
    expect(res.recistCaliper).not.toBeNull();
    expect(res.meanScalar).toBeCloseTo(45, 1);
  });
});
