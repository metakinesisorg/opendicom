import { describe, expect, it } from 'vitest';
import { compileSemanticQuery } from '../src/ai/semanticCompiler';

describe('Zero-Cloud Semantic Optical Compiler', () => {
  it('compiles cortical MRI request with MeshNet-18 auto-trigger when no SEG exists', () => {
    const recipe = compileSemanticQuery('only brain cortex in glass skull', {
      modality: 'MR',
      hasSeg: false,
      segSource: 'none',
      hasPet: false,
    });
    expect(recipe.needsAutoAnatomy).toBe('brain');
    expect(recipe.summary.length).toBeGreaterThan(0);
  });

  it('compiles CT vesselness query with Hessian Frangi vessel boost', () => {
    const recipe = compileSemanticQuery('highlight blood vessels and arteries', {
      modality: 'CT',
      hasSeg: false,
      segSource: 'none',
      hasPet: false,
    });
    expect(recipe.geometryBoost?.vesselness).toBeGreaterThan(0.5);
  });

  it('compiles lesion / tumor isolation when preloaded DICOM-SEG has GTV-1 tumor', () => {
    const recipe = compileSemanticQuery('isolate tumor lesion', {
      modality: 'CT',
      hasSeg: true,
      segSource: 'preloaded',
      hasPet: false,
      segmentLabels: [
        { id: 1, name: 'GTV-1 (Neoplasm, Primary)', color: [1, 0.2, 0.2], opacity: 0.85, visible: true },
        { id: 2, name: 'Lung-Left', color: [0.2, 0.8, 0.9], opacity: 0.4, visible: true },
      ],
    });
    expect(recipe.segEnabled).toBe(true);
    expect(recipe.segVisibility?.[1]).toBe(true);
  });
});
