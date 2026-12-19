import fs from 'node:fs';
import path from 'node:path';
import { unzipSync } from 'fflate';
import { describe, expect, it } from 'vitest';
import { assembleVolumesFromBuffers } from '../src/ingest/dicomParser';
import { dicomCielabToRgb, writeSegFrameToVolume } from '../src/ingest/dicomSeg';

describe('Native Local Binary DICOM-SEG Engine', () => {
  it('converts DICOM 16-bit CIELab to valid sRGB [0..1]', () => {
    // Neutral white: L=100 (65535), a=0 (~32896), b=0 (~32896)
    const white = dicomCielabToRgb(65535, 32896, 32896);
    expect(white[0]).toBeGreaterThan(0.95);
    expect(white[1]).toBeGreaterThan(0.95);
    expect(white[2]).toBeGreaterThan(0.95);

    // Pure black: L=0
    const black = dicomCielabToRgb(0, 32896, 32896);
    expect(black[0]).toBeLessThan(0.05);
    expect(black[1]).toBeLessThan(0.05);
    expect(black[2]).toBeLessThan(0.05);
  });

  it('unpacks LSB-first 1-bit binary frames and preserves lesion overlap priority over enclosing organs', () => {
    const nx = 4;
    const ny = 4;
    const pixelCount = nx * ny;
    const target = new Uint8Array(pixelCount);

    // Frame 0 (Seg 1 = Tumor GTV-1): bits 0, 1, 2 set -> byte 0 = 0b00000111
    // Frame 1 (Seg 2 = Lung): all 16 bits set -> bytes 2..3 = 0xff, 0xff
    const packed = new Uint8Array([0x07, 0x00, 0xff, 0xff]);
    const priority = new Map<number, number>([
      [1, 1000], // Tumor highest priority
      [2, 200], // Lung lower priority
    ]);

    writeSegFrameToVolume({
      target,
      sliceOffset: 0,
      pixelCount,
      frameIndex: 0,
      segmentId: 1,
      bitsAllocated: 1,
      segmentationType: 'BINARY',
      pixelBytes: packed,
      isFullPackedBuffer: true,
      priorityBySegment: priority,
    });
    writeSegFrameToVolume({
      target,
      sliceOffset: 0,
      pixelCount,
      frameIndex: 1,
      segmentId: 2,
      bitsAllocated: 1,
      segmentationType: 'BINARY',
      pixelBytes: packed,
      isFullPackedBuffer: true,
      priorityBySegment: priority,
    });

    // Pixels 0..2 must remain Seg 1 (GTV-1 tumor), while pixels 3..15 are Seg 2 (Lung)
    expect(target[0]).toBe(1);
    expect(target[1]).toBe(1);
    expect(target[2]).toBe(1);
    expect(target[3]).toBe(2);
    expect(target[15]).toBe(2);
  });

  const nsclcZipPath = path.resolve(process.cwd(), 'public/samples/nsclc_lung_tumor_seg.zip');
  const hasNsclcZip = fs.existsSync(nsclcZipPath);

  it.skipIf(!hasNsclcZip)(
    'decodes real NSCLC-Radiomics LUNG1-048 CT + binary DICOM-SEG with GTV-1 tumor intact',
    async () => {
      const zipEntries = unzipSync(fs.readFileSync(nsclcZipPath));
      const inputs = Object.entries(zipEntries).map(([fileName, data]) => ({ fileName, data }));
      const study = await assembleVolumesFromBuffers(inputs);

      const ct = study.volumes.find((v) => v.modality === 'CT');
      const seg = study.volumes.find((v) => v.modality === 'SEG');

      expect(ct).toBeDefined();
      expect(seg).toBeDefined();
      expect(seg!.geometry.dimensions).toEqual([512, 512, 135]);
      expect(seg!.segmentLabels?.length).toBe(4);
      expect(seg!.segmentLabels?.[0].name).toContain('GTV-1');

      // Verify GTV-1 tumor voxels were NOT overwritten by enclosing Lung masks
      let gtvCount = 0;
      const scalars = seg!.scalars as Uint8Array;
      for (let i = 0; i < scalars.length; i++) {
        if (scalars[i] === 1) gtvCount++;
      }
      expect(gtvCount).toBe(17789);
    },
    30_000,
  );
});
