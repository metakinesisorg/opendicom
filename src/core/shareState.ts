/**
 * PHI-free shareable view state encoding & decoding via URL hash and safe query params.
 *
 * Strictly encodes only non-identifying viewer parameters (public case ID, preset,
 * cutaway, render mode, layout, camera orbit, semantic query, hidePhi flag).
 * Local file paths, DICOM PatientName, and PatientID are NEVER written to the URL.
 */

import type { CutawayMode, RenderParams } from './types';

export type ShareLayoutMode = 'quad' | '3d' | 'mpr';

export interface ShareViewState {
  caseId?: string;
  presetId?: string;
  cutawayMode?: CutawayMode;
  renderMode?: RenderParams['renderMode'];
  layout?: ShareLayoutMode;
  camera?: { yaw: number; pitch: number; distance?: number };
  semanticQuery?: string;
  hidePhi?: boolean;
  perf?: 'mobile' | 'desktop';
  /** Optional external public HTTPS ZIP archive URL (?zip=...) */
  externalZipUrl?: string;
  /** Optional external public HTTPS DICOMweb endpoint + study UID (?dicomweb=...&study=...) */
  externalDicomWebUrl?: string;
  externalStudyUid?: string;
}

const VALID_CUTAWAYS = new Set<CutawayMode>(['none', 'half', 'quad', 'slab']);
const VALID_RENDER_MODES = new Set<RenderParams['renderMode']>(['pathtrace', 'dvr', 'mip']);
const VALID_LAYOUTS = new Set<ShareLayoutMode>(['quad', '3d', 'mpr']);

/**
 * Validate external study URLs strictly so only safe HTTPS or relative paths are accepted.
 */
export function isSafePublicUrl(raw: string | null | undefined): boolean {
  if (!raw) return false;
  const trimmed = raw.trim();
  if (!trimmed) return false;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'https:') return true;
    if (
      parsed.protocol === 'http:' &&
      (parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1')
    ) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

function round3(n: number): string {
  return (Math.round(n * 1000) / 1000).toString();
}

export function encodeShareStateHash(state: ShareViewState): string {
  const params = new URLSearchParams();
  if (state.caseId) params.set('case', state.caseId);
  if (state.presetId) params.set('preset', state.presetId);
  if (state.cutawayMode && state.cutawayMode !== 'none') params.set('cut', state.cutawayMode);
  if (state.renderMode && state.renderMode !== 'pathtrace') params.set('mode', state.renderMode);
  if (state.layout && state.layout !== 'quad') params.set('layout', state.layout);
  if (state.camera && Number.isFinite(state.camera.yaw) && Number.isFinite(state.camera.pitch)) {
    const parts = [round3(state.camera.yaw), round3(state.camera.pitch)];
    if (state.camera.distance !== undefined && Number.isFinite(state.camera.distance)) {
      parts.push(round3(state.camera.distance));
    }
    params.set('cam', parts.join(','));
  }
  if (state.semanticQuery && state.semanticQuery.trim().length > 0) {
    params.set('q', state.semanticQuery.trim().slice(0, 120));
  }
  if (state.hidePhi) params.set('phi', '0');
  if (state.perf === 'mobile' || state.perf === 'desktop') params.set('perf', state.perf);
  const str = params.toString();
  return str ? `#${str}` : '';
}

export function buildShareUrl(baseHref: string, state: ShareViewState): string {
  const url = new URL(baseHref);
  url.hash = encodeShareStateHash(state);
  return url.toString();
}

export function parseShareStateFromLocation(search: string, hash: string): ShareViewState {
  const out: ShareViewState = {};

  const queryParams = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
  const rawHash = hash.startsWith('#') ? hash.slice(1) : hash;
  const hashParams = new URLSearchParams(rawHash);

  const get = (key: string): string | null => hashParams.get(key) ?? queryParams.get(key);

  const caseId = get('case');
  if (caseId && /^[a-z0-9_-]{1,64}$/i.test(caseId)) {
    out.caseId = caseId;
  }

  const presetId = get('preset');
  if (presetId && /^[a-z0-9_-]{1,64}$/i.test(presetId)) {
    out.presetId = presetId;
  }

  const cut = get('cut') as CutawayMode | null;
  if (cut && VALID_CUTAWAYS.has(cut)) {
    out.cutawayMode = cut;
  }

  const mode = get('mode') as RenderParams['renderMode'] | null;
  if (mode && VALID_RENDER_MODES.has(mode)) {
    out.renderMode = mode;
  }

  const layout = get('layout') as ShareLayoutMode | null;
  if (layout && VALID_LAYOUTS.has(layout)) {
    out.layout = layout;
  }

  const camRaw = get('cam');
  if (camRaw) {
    const nums = camRaw.split(',').map((p) => Number.parseFloat(p));
    if (nums.length >= 2 && Number.isFinite(nums[0]) && Number.isFinite(nums[1])) {
      const yaw = Math.max(-Math.PI * 4, Math.min(Math.PI * 4, nums[0]));
      const pitch = Math.max(-1.52, Math.min(1.52, nums[1]));
      const distance =
        nums.length >= 3 && Number.isFinite(nums[2]) && nums[2] > 10 && nums[2] < 20000
          ? nums[2]
          : undefined;
      out.camera = { yaw, pitch, distance };
    }
  }

  const q = get('q');
  if (q && q.trim().length > 0) {
    out.semanticQuery = q.trim().slice(0, 120);
  }

  const phi = get('phi');
  if (phi === '0' || phi === 'hide' || phi === 'anon') {
    out.hidePhi = true;
  }

  const perf = get('perf');
  if (perf === 'mobile' || perf === 'desktop') {
    out.perf = perf;
  }

  const zipUrl = queryParams.get('zip');
  if (zipUrl && isSafePublicUrl(zipUrl)) {
    out.externalZipUrl = zipUrl.trim();
  }

  const dicomWebUrl = queryParams.get('dicomweb');
  const studyUid = queryParams.get('study');
  if (studyUid && /^[0-9.]{5,128}$/.test(studyUid.trim())) {
    out.externalStudyUid = studyUid.trim();
    if (dicomWebUrl && isSafePublicUrl(dicomWebUrl)) {
      out.externalDicomWebUrl = dicomWebUrl.trim();
    }
  }

  return out;
}
