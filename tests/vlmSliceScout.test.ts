import { describe, expect, it } from 'vitest';
import {
  VLM_PROVIDER_PRESETS,
  isLocalEndpointUrl,
  parseVlmScoutResponse,
} from '../src/ai/vlmSliceScout';

describe('Opt-In BYOK VLM Slice Scout', () => {
  it('distinguishes local Ollama/LM Studio endpoints from remote cloud endpoints', () => {
    expect(isLocalEndpointUrl('http://localhost:11434/v1/chat/completions')).toBe(true);
    expect(isLocalEndpointUrl('http://127.0.0.1:1234/v1/chat/completions')).toBe(true);
    expect(isLocalEndpointUrl('https://integrate.api.nvidia.com/v1/chat/completions')).toBe(false);
    expect(isLocalEndpointUrl('http://localhost.evil.com/v1/chat/completions')).toBe(false);
    expect(VLM_PROVIDER_PRESETS.some((p) => p.id === 'ollama' && p.isLocal)).toBe(true);
    expect(VLM_PROVIDER_PRESETS.some((p) => p.id === 'nvidia-nim' && p.requiresKey)).toBe(true);
  });

  it('parses fenced or plain JSON slice scout coordinates and clamps bounds safely', () => {
    const fenced =
      '```json\n{"found": true, "tile": 11, "x": 0.41, "y": 0.56, "radiusMm": 28, "finding": "Right apical lung mass"}\n```';
    const parsed = parseVlmScoutResponse(fenced);
    expect(parsed.found).toBe(true);
    expect(parsed.tile).toBe(11);
    expect(parsed.x).toBeCloseTo(0.41, 3);
    expect(parsed.y).toBeCloseTo(0.56, 3);
    expect(parsed.radiusMm).toBe(28);
    expect(parsed.finding).toBe('Right apical lung mass');

    const clamped = parseVlmScoutResponse('{"found":true,"tile":99,"x":-0.5,"y":2.0,"radiusMm":500}');
    expect(clamped.tile).toBe(16);
    expect(clamped.x).toBe(0.04);
    expect(clamped.y).toBe(0.96);
    expect(clamped.radiusMm).toBe(75);
  });
});
