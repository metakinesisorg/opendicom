import { describe, expect, it } from 'vitest';
import {
  buildShareUrl,
  encodeShareStateHash,
  isSafePublicUrl,
  parseShareStateFromLocation,
} from '../src/core/shareState';

describe('PHI-Free Shareable View State', () => {
  it('round-trips public case, preset, cutaway, render mode, layout, camera, and hidePhi', () => {
    const url = buildShareUrl('https://metakinesis.org/dicom/', {
      caseId: 'nsclc-lung-tumor',
      presetId: 'ct-lung-nodule',
      cutawayMode: 'quad',
      renderMode: 'dvr',
      layout: '3d',
      camera: { yaw: 0.58, pitch: 0.32, distance: 420.5 },
      semanticQuery: 'show tumor',
      hidePhi: true,
    });

    const parsedUrl = new URL(url);
    const decoded = parseShareStateFromLocation(parsedUrl.search, parsedUrl.hash);

    expect(decoded.caseId).toBe('nsclc-lung-tumor');
    expect(decoded.presetId).toBe('ct-lung-nodule');
    expect(decoded.cutawayMode).toBe('quad');
    expect(decoded.renderMode).toBe('dvr');
    expect(decoded.layout).toBe('3d');
    expect(decoded.camera?.yaw).toBeCloseTo(0.58, 3);
    expect(decoded.camera?.pitch).toBeCloseTo(0.32, 3);
    expect(decoded.camera?.distance).toBeCloseTo(420.5, 2);
    expect(decoded.semanticQuery).toBe('show tumor');
    expect(decoded.hidePhi).toBe(true);
  });

  it('omits defaults cleanly for minimal share URLs', () => {
    const hash = encodeShareStateHash({
      caseId: 'upenn-gbm',
      cutawayMode: 'none',
      renderMode: 'pathtrace',
      layout: 'quad',
    });
    expect(hash).toBe('#case=upenn-gbm');
  });

  it('rejects unsafe external URL schemes and accepts strict HTTPS URLs', () => {
    expect(isSafePublicUrl('https://example.org/scan.zip')).toBe(true);
    expect(isSafePublicUrl('http://127.0.0.1:5173/scan.zip')).toBe(true);
    expect(isSafePublicUrl('javascript:alert(1)')).toBe(false);
    expect(isSafePublicUrl('data:text/html,hi')).toBe(false);
    expect(isSafePublicUrl('file:///etc/passwd')).toBe(false);
    expect(isSafePublicUrl('http://insecure.example.com/scan.zip')).toBe(false);
    expect(isSafePublicUrl('http://localhost.evil.com/scan.zip')).toBe(false);
    expect(isSafePublicUrl('http://127.0.0.1.evil.com/scan.zip')).toBe(false);

    const decoded = parseShareStateFromLocation(
      '?zip=javascript:alert(1)&dicomweb=https://idc.org/dicomweb&study=1.2.840.113619.2.55',
      '',
    );
    expect(decoded.externalZipUrl).toBeUndefined();
    expect(decoded.externalDicomWebUrl).toBe('https://idc.org/dicomweb');
    expect(decoded.externalStudyUid).toBe('1.2.840.113619.2.55');
  });
});
