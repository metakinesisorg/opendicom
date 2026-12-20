/**
 * Opt-In BYOK Multimodal Slice Scout (Local Ollama / MedGemma · NVIDIA NIM · OpenAI-Compatible)
 *
 * Renders an anonymized 4x4 (16-slice) axial contact sheet directly from the active volume
 * (zero PHI burned in), sends it with an optional clinical note to a user-configured
 * OpenAI-compatible vision endpoint, parses the returned target slice & normalized coordinates,
 * and hands the 3D seed point to Kinesis's local 3D lesion isolator.
 *
 * Privacy contract:
 *  - Strictly opt-in; never issues any network request unless explicitly triggered by the user.
 *  - API keys are never persisted to URLs or sent to Metakinesis servers.
 *  - Non-localhost endpoints require explicit user anonymization confirmation.
 */

import { isSafePublicUrl } from '../core/shareState';
import type { Vec3, VolumeData } from '../core/types';

export type VlmProviderPresetId = 'ollama' | 'nvidia-nim' | 'lmstudio' | 'custom';

export interface VlmProviderPreset {
  id: VlmProviderPresetId;
  label: string;
  endpointUrl: string;
  defaultModel: string;
  requiresKey: boolean;
  isLocal: boolean;
}

export const VLM_PROVIDER_PRESETS: readonly VlmProviderPreset[] = [
  {
    id: 'ollama',
    label: 'Local Ollama (Offline)',
    endpointUrl: 'http://localhost:11434/v1/chat/completions',
    defaultModel: 'medgemma',
    requiresKey: false,
    isLocal: true,
  },
  {
    id: 'nvidia-nim',
    label: 'NVIDIA NIM (BYOK Token)',
    endpointUrl: 'https://integrate.api.nvidia.com/v1/chat/completions',
    defaultModel: 'meta/llama-3.2-90b-vision-instruct',
    requiresKey: true,
    isLocal: false,
  },
  {
    id: 'lmstudio',
    label: 'LM Studio / llama.cpp (Offline)',
    endpointUrl: 'http://localhost:1234/v1/chat/completions',
    defaultModel: 'local-model',
    requiresKey: false,
    isLocal: true,
  },
  {
    id: 'custom',
    label: 'Custom OpenAI-Compatible Endpoint',
    endpointUrl: '',
    defaultModel: '',
    requiresKey: false,
    isLocal: false,
  },
];

export interface VlmScoutConfig {
  endpointUrl: string;
  model: string;
  apiKey?: string;
  clinicalNote?: string;
  anonymizationConfirmed?: boolean;
}

export interface ContactSheetTile {
  tileIndex: number; // 1-based (1..16)
  sliceIndex: number; // 0-based volume Z index
  sliceW: number; // normalized [0..1]
}

export interface ContactSheetPayload {
  dataUrl: string;
  tiles: ContactSheetTile[];
}

export interface VlmScoutPrediction {
  found: boolean;
  tile: number; // 1..16
  x: number; // 0..1 within tile (R->L)
  y: number; // 0..1 within tile (A->P)
  radiusMm: number;
  finding: string;
}

export interface VlmScoutResult {
  prediction: VlmScoutPrediction;
  seedUvw: Vec3;
  sliceIndex: number; // 1-based axial slice index
  sliceCount: number;
  rawContent: string;
}

export function isLocalEndpointUrl(raw: string): boolean {
  try {
    const parsed = new URL(raw.trim());
    return parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1';
  } catch {
    return false;
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Render an anonymized 4x4 (16-slice) axial contact sheet (1024x1024 JPEG) spanning the
 * active anatomical Z-range of the volume with S1..S16 labels and R/L markers only.
 */
export function renderAnonymizedContactSheet(
  volume: VolumeData,
  windowCenter: number,
  windowWidth: number,
): ContactSheetPayload {
  const [nx, ny, nz] = volume.geometry.dimensions;
  const strideZ = nx * ny;
  const scalars = volume.scalars;
  const isCT = volume.modality === 'CT';

  // Detect active anatomical Z-span so empty air end-slices don't waste contact-sheet tiles
  let zStart = Math.floor(nz * 0.08);
  let zEnd = Math.max(zStart, Math.floor(nz * 0.92));
  const emptyThresh = isCT ? -750 : volume.scalarMin + (volume.scalarMax - volume.scalarMin) * 0.08;
  let firstNonEmpty = -1;
  let lastNonEmpty = -1;
  for (let z = 0; z < nz; z++) {
    const zOff = z * strideZ;
    let hits = 0;
    for (let y = 0; y < ny; y += 8) {
      const row = zOff + y * nx;
      for (let x = 0; x < nx; x += 8) {
        if (scalars[row + x] > emptyThresh) hits++;
      }
    }
    if (hits >= 12) {
      if (firstNonEmpty < 0) firstNonEmpty = z;
      lastNonEmpty = z;
    }
  }
  if (firstNonEmpty >= 0 && lastNonEmpty > firstNonEmpty + 8) {
    zStart = firstNonEmpty;
    zEnd = lastNonEmpty;
  }

  const gridCols = 4;
  const gridRows = 4;
  const tileSize = 256;
  const totalTiles = gridCols * gridRows;
  const canvas = document.createElement('canvas');
  canvas.width = gridCols * tileSize;
  canvas.height = gridRows * tileSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not initialize 2D canvas for contact sheet');
  }
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const wlMin = windowCenter - windowWidth * 0.5;
  const invWl = 255 / Math.max(1e-3, windowWidth);
  const tiles: ContactSheetTile[] = [];
  const tileImg = ctx.createImageData(tileSize, tileSize);
  const pixels = tileImg.data;

  for (let t = 0; t < totalTiles; t++) {
    const frac = totalTiles > 1 ? t / (totalTiles - 1) : 0.5;
    const zIdx = Math.min(nz - 1, Math.max(0, Math.round(zStart + frac * (zEnd - zStart))));
    const zOff = zIdx * strideZ;
    tiles.push({
      tileIndex: t + 1,
      sliceIndex: zIdx,
      sliceW: (zIdx + 0.5) / Math.max(1, nz),
    });

    for (let py = 0; py < tileSize; py++) {
      const sy = Math.min(ny - 1, Math.floor(((py + 0.5) / tileSize) * ny));
      const rowOff = zOff + sy * nx;
      const outRow = py * tileSize * 4;
      for (let px = 0; px < tileSize; px++) {
        const sx = Math.min(nx - 1, Math.floor(((px + 0.5) / tileSize) * nx));
        const g = clamp(Math.round((scalars[rowOff + sx] - wlMin) * invWl), 0, 255);
        const o = outRow + px * 4;
        pixels[o] = g;
        pixels[o + 1] = g;
        pixels[o + 2] = g;
        pixels[o + 3] = 255;
      }
    }

    const col = t % gridCols;
    const row = Math.floor(t / gridCols);
    const ox = col * tileSize;
    const oy = row * tileSize;
    ctx.putImageData(tileImg, ox, oy);

    // Subtle tile border and non-PHI slice badge (S1..S16 + R/L)
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    ctx.strokeRect(ox + 0.5, oy + 0.5, tileSize - 1, tileSize - 1);

    ctx.fillStyle = 'rgba(0,0,0,0.65)';
    ctx.fillRect(ox + 4, oy + 4, 34, 18);
    ctx.fillStyle = '#f2f4f8';
    ctx.font = 'bold 12px monospace';
    ctx.fillText(`S${t + 1}`, ox + 8, oy + 17);
  }

  const dataUrl = canvas.toDataURL('image/jpeg', 0.86);
  return { dataUrl, tiles };
}

/**
 * Parse strict or markdown-fenced JSON returned by a vision-language model.
 */
export function parseVlmScoutResponse(rawText: string): VlmScoutPrediction {
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();

  const jsonStart = cleaned.indexOf('{');
  const jsonEnd = cleaned.lastIndexOf('}');
  if (jsonStart < 0 || jsonEnd <= jsonStart) {
    throw new Error('Model response did not contain a JSON object');
  }

  const parsed = JSON.parse(cleaned.slice(jsonStart, jsonEnd + 1)) as Record<string, unknown>;
  const found = parsed.found !== false;
  const tile = clamp(Math.round(Number(parsed.tile ?? parsed.slice ?? 8)), 1, 16);
  const x = clamp(Number(parsed.x ?? 0.5), 0.04, 0.96);
  const y = clamp(Number(parsed.y ?? 0.5), 0.04, 0.96);
  const radiusMm = clamp(Number(parsed.radiusMm ?? parsed.radius_mm ?? 28), 8, 75);
  const finding =
    typeof parsed.finding === 'string' && parsed.finding.trim().length > 0
      ? parsed.finding.trim().slice(0, 140)
      : 'Candidate focal lesion';

  return {
    found: Number.isFinite(tile) && found,
    tile: Number.isFinite(tile) ? tile : 8,
    x: Number.isFinite(x) ? x : 0.5,
    y: Number.isFinite(y) ? y : 0.5,
    radiusMm: Number.isFinite(radiusMm) ? radiusMm : 28,
    finding,
  };
}

interface TauriInternals {
  invoke?: (cmd: string, args?: Record<string, unknown>) => Promise<string>;
}

async function postJsonWithDesktopFallback(
  url: string,
  headers: Record<string, string>,
  body: string,
): Promise<string> {
  // When running inside the Tauri v2 desktop app, use the native CORS-free relay command
  const tauri = (window as unknown as { __TAURI_INTERNALS__?: TauriInternals }).__TAURI_INTERNALS__;
  if (tauri?.invoke) {
    return tauri.invoke('proxy_ai_request', { url, headers, body });
  }

  let resp: Response;
  try {
    resp = await fetch(url, {
      method: 'POST',
      headers,
      body,
    });
  } catch (err) {
    const isLocal = isLocalEndpointUrl(url);
    throw new Error(
      isLocal
        ? `Could not reach local endpoint (${url}). Ensure Ollama/LM Studio is running with CORS allowed (OLLAMA_ORIGINS="*").`
        : `Network or browser CORS error calling ${url}. Cloud endpoints like NVIDIA NIM often require the Kinesis Desktop app (or a CORS-enabled proxy). (${err instanceof Error ? err.message : String(err)})`,
    );
  }

  const text = await resp.text();
  if (!resp.ok) {
    throw new Error(`Endpoint returned HTTP ${resp.status}: ${text.slice(0, 180)}`);
  }
  return text;
}

/**
 * Run opt-in BYOK vision-language slice scouting on an anonymized 16-slice axial contact sheet.
 */
export async function runVlmSliceScout(args: {
  volume: VolumeData;
  windowCenter: number;
  windowWidth: number;
  config: VlmScoutConfig;
}): Promise<VlmScoutResult> {
  const { volume, windowCenter, windowWidth, config } = args;
  const endpointUrl = config.endpointUrl.trim();
  const model = config.model.trim();
  if (!isSafePublicUrl(endpointUrl)) {
    throw new Error('Endpoint URL must be https:// or http://localhost / http://127.0.0.1');
  }
  if (!model) {
    throw new Error('Specify a model name (e.g. medgemma or meta/llama-3.2-90b-vision-instruct)');
  }

  const isLocal = isLocalEndpointUrl(endpointUrl);
  if (!isLocal && !config.anonymizationConfirmed) {
    throw new Error('Confirm that this scan is anonymized before calling a remote endpoint');
  }

  const sheet = renderAnonymizedContactSheet(volume, windowCenter, windowWidth);
  const noteBlock = config.clinicalNote?.trim()
    ? `Clinical context: ${config.clinicalNote.trim().slice(0, 500)}\n`
    : '';

  const prompt =
    `You are assisting with research medical image localization on an anonymized ${volume.modality} axial contact sheet.\n` +
    `The image is a 4x4 grid of 16 axial slices labeled S1 through S16 (radiological orientation: left side of each tile is patient Right, top is Anterior).\n` +
    noteBlock +
    `Identify the single tile S1..S16 showing the primary focal lesion/mass at its largest cross-section, and estimate its normalized center (x, y) within that tile in [0.0, 1.0].\n` +
    `Respond ONLY with valid JSON: {"found": true, "tile": 8, "x": 0.42, "y": 0.55, "radiusMm": 30, "finding": "brief 6-word description"}`;

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
  };
  if (config.apiKey?.trim()) {
    headers.Authorization = `Bearer ${config.apiKey.trim()}`;
  }

  const payload = JSON.stringify({
    model,
    temperature: 0.1,
    max_tokens: 220,
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: prompt },
          { type: 'image_url', image_url: { url: sheet.dataUrl } },
        ],
      },
    ],
  });

  const rawResp = await postJsonWithDesktopFallback(endpointUrl, headers, payload);
  const parsedResp = JSON.parse(rawResp) as {
    choices?: Array<{ message?: { content?: string } }>;
    message?: { content?: string };
  };
  const content =
    parsedResp.choices?.[0]?.message?.content ?? parsedResp.message?.content ?? rawResp;
  const prediction = parseVlmScoutResponse(String(content));

  const matchedTile = sheet.tiles[prediction.tile - 1] ?? sheet.tiles[0];
  const seedUvw: Vec3 = [prediction.x, prediction.y, matchedTile.sliceW];
  const sliceCount = Math.max(1, volume.geometry.dimensions[2]);
  const sliceIndex = Math.min(sliceCount, matchedTile.sliceIndex + 1);

  return {
    prediction,
    seedUvw,
    sliceIndex,
    sliceCount,
    rawContent: String(content),
  };
}
