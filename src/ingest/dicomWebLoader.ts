import type {
  Modality,
  PetSliceMetadata,
  SliceHeaderMetadata,
  StudyCollection,
  Vec3,
  VolumeData,
} from '../core/types';
import { decodeFrameBytes, TRANSFER_SYNTAX } from './codecs';
import {
  assembleVolumesFromBuffers,
  buildVolumeFromHeaderSlices,
  type DicomBufferInput,
  type HeaderSlice,
  type IngestProgressCallback,
} from './dicomParser';
import { extractZipBuffers } from './localIngest';
import { computePetSuvFactor } from './petSuv';

/* -------------------------------------------------------------------------- */
/* Showcase studies                                                           */
/* -------------------------------------------------------------------------- */

export const DEFAULT_DICOMWEB_BASE_URL = 'https://d14fa38qiwhyfd.cloudfront.net/dicomweb';

export interface ShowcaseDicomWebStudy {
  id: string;
  label: string;
  name: string;
  description: string;
  studyInstanceUID: string;
  uid: string;
  patientName: string;
  modalities: string[];
}

export const SHOWCASE_DICOMWEB_STUDIES: ShowcaseDicomWebStudy[] = [
  {
    id: 'lung1-001',
    label: 'LUNG1-001',
    name: 'LUNG1-001',
    description: 'NSCLC-Radiomics — planning CT with expert thoracic tumor contours',
    studyInstanceUID: '1.3.6.1.4.1.32722.99.99.239341353911714368772597187099978969331',
    uid: '1.3.6.1.4.1.32722.99.99.239341353911714368772597187099978969331',
    patientName: 'LUNG1-001',
    modalities: ['CT', 'SEG'],
  },
  {
    id: 'tcga-cv-5973',
    label: 'TCGA-CV-5973',
    name: 'TCGA-CV-5973',
    description: 'TCGA Head & Neck — contrast-enhanced neck CT',
    studyInstanceUID: '1.3.6.1.4.1.14519.5.2.1.1706.4009.192455081946878476141947586891',
    uid: '1.3.6.1.4.1.14519.5.2.1.1706.4009.192455081946878476141947586891',
    patientName: 'TCGA-CV-5973',
    modalities: ['CT'],
  },
  {
    id: 'pd-1-lung-00033',
    label: 'PD-1-Lung-00033',
    name: 'PD-1-Lung-00033',
    description: 'Anti-PD-1 lung cancer — PET/CT with AI FDG tumor segmentation',
    studyInstanceUID: '1.3.6.1.4.1.14519.5.2.1.3098.5025.285242291560760827564488897577',
    uid: '1.3.6.1.4.1.14519.5.2.1.3098.5025.285242291560760827564488897577',
    patientName: 'PD-1-Lung-00033',
    modalities: ['CT', 'PT', 'SEG'],
  },
];

/* -------------------------------------------------------------------------- */
/* DICOMweb JSON helpers                                                      */
/* -------------------------------------------------------------------------- */

type DicomJsonTag = {
  vr?: string;
  Value?: unknown[];
  InlineBinary?: string;
  BulkDataURI?: string;
};

type DicomJson = Record<string, DicomJsonTag | undefined>;

function tagNode(meta: DicomJson, tag: string): DicomJsonTag | undefined {
  // DICOM JSON servers differ on hex-digit casing (0020000D vs 0020000d).
  return meta[tag] ?? meta[tag.toUpperCase()] ?? meta[tag.toLowerCase()];
}

function tagValues(meta: DicomJson, tag: string): unknown[] {
  return tagNode(meta, tag)?.Value ?? [];
}

function scalarString(value: unknown): string | undefined {
  if (value === null || value === undefined) return undefined;
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    if (typeof record.Alphabetic === 'string') return record.Alphabetic;
    if (typeof record.Value === 'string') return record.Value;
  }
  return undefined;
}

function decodeInlineBinary(base64: string): string {
  try {
    if (typeof atob === 'function') return atob(base64);
  } catch {
    // Fall through to empty string.
  }
  return '';
}

function tagString(meta: DicomJson, tag: string): string | undefined {
  const node = tagNode(meta, tag);
  if (!node) return undefined;
  const first = tagValues(meta, tag)[0];
  const value = scalarString(first);
  if (value !== undefined) return value;
  if (node.InlineBinary) {
    const decoded = decodeInlineBinary(node.InlineBinary).replace(/\0+$/g, '').trim();
    return decoded || undefined;
  }
  return undefined;
}

function tagNumber(meta: DicomJson, tag: string): number | undefined {
  const node = tagNode(meta, tag);
  if (!node) return undefined;
  const values = tagValues(meta, tag);
  if (values.length) {
    const value = values[0];
    const parsed =
      typeof value === 'number'
        ? value
        : typeof value === 'string'
          ? Number.parseFloat(value)
          : NaN;
    if (Number.isFinite(parsed)) return parsed;
  }
  if (node.InlineBinary) {
    const decoded = decodeInlineBinary(node.InlineBinary).replace(/\0+$/g, '').trim();
    const parsed = Number.parseFloat(decoded);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function tagNumbers(meta: DicomJson, tag: string): number[] {
  return tagValues(meta, tag)
    .map((value) => {
      if (typeof value === 'number') return value;
      if (typeof value === 'string') return Number.parseFloat(value);
      return NaN;
    })
    .filter((value): value is number => Number.isFinite(value));
}

function tagItems(meta: DicomJson, tag: string): DicomJson[] {
  return tagValues(meta, tag).filter(
    (value): value is DicomJson => typeof value === 'object' && value !== null,
  ) as DicomJson[];
}

function firstItem(meta: DicomJson, tag: string): DicomJson | undefined {
  return tagItems(meta, tag)[0];
}

/* -------------------------------------------------------------------------- */
/* Slice header conversion                                                    */
/* -------------------------------------------------------------------------- */

function normalizeModality(modality: string | undefined): Modality {
  const upper = (modality ?? '').trim().toUpperCase();
  if (upper === 'CT') return 'CT';
  if (upper === 'PT' || upper === 'PET') return 'PT';
  if (upper === 'MR') return 'MR';
  if (upper === 'SEG') return 'SEG';
  if (upper === 'RTSTRUCT') return 'RTSTRUCT';
  if (upper === 'RTDOSE') return 'RTDOSE';
  return 'OTHER';
}

function parsePetMetadata(meta: DicomJson, rescaleSlope: number, rescaleIntercept: number): PetSliceMetadata {
  const sequence = firstItem(meta, '00540016');

  const totalDose =
    (sequence ? tagNumber(sequence, '00181074') : undefined) ??
    tagNumber(meta, '00181074');
  const halfLife =
    (sequence ? tagNumber(sequence, '00181075') : undefined) ??
    tagNumber(meta, '00181075');
  let startTime =
    (sequence ? tagString(sequence, '00181072') : undefined) ??
    tagString(meta, '00181072');
  const startDateTime =
    (sequence ? tagString(sequence, '00181078') : undefined) ??
    tagString(meta, '00181078');
  if (!startTime && startDateTime) {
    const match = /^\d{8}(\d{6}(?:\.\d+)?)$/.exec(startDateTime.trim());
    if (match) startTime = match[1];
  }

  const pet: PetSliceMetadata = {
    units: tagString(meta, '00541001') ?? 'BQML',
    suvType: tagString(meta, '00541006'),
    patientWeightKg: tagNumber(meta, '00101030'),
    patientHeightM: tagNumber(meta, '00101020'),
    patientSex: tagString(meta, '00100040'),
    seriesTime: tagString(meta, '00080031'),
    acquisitionTime: tagString(meta, '00080032'),
    radiopharmaceuticalStartTime: startTime,
    radionuclideTotalDoseBq: totalDose,
    radionuclideHalfLifeSec: halfLife,
    decayCorrection: tagString(meta, '00541102'),
    frameReferenceTimeMs: tagNumber(meta, '00541300'),
    philipsSuvScaleFactor: tagNumber(meta, '70531000'),
    philipsActivityScaleFactor: tagNumber(meta, '70531009'),
  };

  const result = computePetSuvFactor(pet, rescaleSlope, rescaleIntercept);
  if (result.warning) pet.suvWarning = result.warning;
  return pet;
}

function parseHeaderFromMetadata(
  meta: DicomJson,
  instanceUID: string,
  seriesDescriptionFallback = '',
): SliceHeaderMetadata {
  const rows = Math.round(tagNumber(meta, '00280010') ?? 0);
  const columns = Math.round(tagNumber(meta, '00280011') ?? 0);
  const bitsAllocated = Math.round(tagNumber(meta, '00280100') ?? 16);
  const bitsStored = Math.round(tagNumber(meta, '00280101') ?? bitsAllocated);
  const highBit = Math.round(tagNumber(meta, '00280102') ?? Math.max(0, bitsStored - 1));
  const pixelRepresentation = (tagNumber(meta, '00280103') ?? 0) === 1 ? 1 : 0;
  const samplesPerPixel = Math.round(tagNumber(meta, '00280002') ?? 1);
  const modality = normalizeModality(tagString(meta, '00080060'));
  const pixelSpacing = tagNumbers(meta, '00280030');
  const iop = tagNumbers(meta, '00200037');
  const ipp = tagNumbers(meta, '00200032');
  const rescaleSlopeRaw = tagNumber(meta, '00281053') ?? 1;
  const rescaleIntercept = tagNumber(meta, '00281052') ?? 0;
  const rescaleSlope = rescaleSlopeRaw !== 0 ? rescaleSlopeRaw : 1;

  const sopInstanceUID = tagString(meta, '00080018') ?? instanceUID;
  const header: SliceHeaderMetadata = {
    id: `${tagString(meta, '0020000e') ?? 'series'}:${sopInstanceUID}`,
    fileName: tagString(meta, '00080018') ?? instanceUID,
    studyInstanceUID: tagString(meta, '0020000d') ?? '',
    seriesInstanceUID: tagString(meta, '0020000e') ?? '',
    sopInstanceUID,
    frameOfReferenceUID: tagString(meta, '00200052') ?? '',
    modality,
    patientName: tagString(meta, '00100010') ?? '',
    patientId: tagString(meta, '00100020') ?? '',
    studyDate: tagString(meta, '00080020') ?? '',
    studyDescription: tagString(meta, '00081030') ?? '',
    seriesDescription: tagString(meta, '0008103e') ?? seriesDescriptionFallback,
    seriesNumber: tagNumber(meta, '00200011') ?? 0,
    instanceNumber: tagNumber(meta, '00200013') ?? 0,
    rows,
    columns,
    bitsAllocated,
    bitsStored,
    highBit,
    pixelRepresentation,
    samplesPerPixel,
    photometricInterpretation: tagString(meta, '00280004') ?? 'MONOCHROME2',
    transferSyntaxUID: tagString(meta, '00020010') ?? TRANSFER_SYNTAX.explicitLittleEndian,
    pixelSpacing: [pixelSpacing[0] ?? 1, pixelSpacing[1] ?? 1],
    sliceThickness: tagNumber(meta, '00180050') ?? 1,
    imagePositionPatient: [ipp[0] ?? 0, ipp[1] ?? 0, ipp[2] ?? 0],
    imageOrientationPatient: [
      iop[0] ?? 1,
      iop[1] ?? 0,
      iop[2] ?? 0,
      iop[3] ?? 0,
      iop[4] ?? 1,
      iop[5] ?? 0,
    ],
    rescaleSlope,
    rescaleIntercept,
    windowCenter: tagNumber(meta, '00281050') ?? 40,
    windowWidth: tagNumber(meta, '00281051') ?? 400,
    pixelDataOffset: -1,
    pixelDataLength: -1,
  };

  if (modality === 'PT') {
    header.pet = parsePetMetadata(meta, header.rescaleSlope, header.rescaleIntercept);
  }
  return header;
}

function extractPerFramePositions(meta: DicomJson, numberOfFrames: number): Vec3[] {
  if (numberOfFrames <= 1) return [];
  const groups = tagItems(meta, '52009230');
  if (groups.length !== numberOfFrames) return [];

  const positions: Vec3[] = [];
  for (const group of groups) {
    const plane = firstItem(group, '00209113') ?? group;
    const ipp = tagNumbers(plane, '00200032');
    if (ipp.length < 3) return [];
    positions.push([ipp[0], ipp[1], ipp[2]]);
  }
  return positions;
}

function perFrameSegmentNumbers(meta: DicomJson, numberOfFrames: number): number[] {
  const groups = tagItems(meta, '52009230');
  const segments = new Array<number>(numberOfFrames).fill(1);
  for (let i = 0; i < Math.min(groups.length, numberOfFrames); i++) {
    const segmentItem = firstItem(groups[i], '0062000a');
    const number = segmentItem ? tagNumber(segmentItem, '0062000b') : undefined;
    if (number && number > 0) segments[i] = Math.round(number);
  }
  return segments;
}

function segmentLabelsFromMetadata(meta: DicomJson): VolumeData['segmentLabels'] {
  const palette: Vec3[] = [
    [1.0, 0.22, 0.18],
    [1.0, 0.78, 0.12],
    [0.12, 0.82, 1.0],
    [0.45, 1.0, 0.42],
    [0.82, 0.36, 1.0],
    [1.0, 0.5, 0.15],
  ];
  const segments = tagItems(meta, '00620002');
  if (!segments.length) return undefined;
  return segments
    .map((segment, index) => {
      const id = Math.round(tagNumber(segment, '00620004') ?? index + 1);
      return {
        id,
        name: tagString(segment, '00620005') ?? `Segment ${id}`,
        color: palette[index % palette.length],
        opacity: 0.55,
        visible: true,
      };
    })
    .filter((segment) => segment.id > 0);
}

/* -------------------------------------------------------------------------- */
/* Multipart / WADO-RS frames                                                 */
/* -------------------------------------------------------------------------- */

interface FramePart {
  bytes: Uint8Array;
  transferSyntaxUID?: string;
}

function asciiBytes(value: string): Uint8Array {
  const out = new Uint8Array(value.length);
  for (let i = 0; i < value.length; i++) out[i] = value.charCodeAt(i) & 0xff;
  return out;
}

function decodeAscii(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i]);
  return out;
}

function indexOfBytes(haystack: Uint8Array, needle: Uint8Array, from = 0): number {
  if (!needle.length) return -1;
  const max = haystack.length - needle.length;
  outer: for (let i = Math.max(0, from); i <= max; i++) {
    for (let j = 0; j < needle.length; j++) {
      if (haystack[i + j] !== needle[j]) continue outer;
    }
    return i;
  }
  return -1;
}

function transferSyntaxFromHeaders(headers: string): string | undefined {
  const match = /transfer-syntax\s*=\s*"?([0-9.]+)"?/i.exec(headers);
  return match?.[1];
}

/**
 * Parse a WADO-RS `multipart/related` body without decoding binary payloads as
 * text. The boundary is taken from the Content-Type header, or inferred from
 * the first body line for servers (including this CloudFront showcase) that
 * omit it from the top-level header.
 */
export function parseMultipartRelated(body: Uint8Array, contentType: string): FramePart[] {
  if (!body.length) return [];

  let boundary = /boundary\s*=\s*"?([^";,\s]+)"?/i.exec(contentType)?.[1];
  if (!boundary && body[0] === 0x2d && body[1] === 0x2d) {
    let end = 2;
    while (end < body.length && body[end] !== 0x0d && body[end] !== 0x0a) end++;
    boundary = decodeAscii(body.subarray(2, end));
  }
  if (!boundary) {
    // Some servers return the raw payload even for a multipart request.
    return [{ bytes: new Uint8Array(body), transferSyntaxUID: transferSyntaxFromHeaders(contentType) }];
  }

  const delimiter = asciiBytes(`--${boundary}`);
  const crlfcrlf = new Uint8Array([0x0d, 0x0a, 0x0d, 0x0a]);
  const parts: FramePart[] = [];

  let cursor = indexOfBytes(body, delimiter, 0);
  while (cursor >= 0) {
    let position = cursor + delimiter.length;
    if (body[position] === 0x2d && body[position + 1] === 0x2d) break; // closing delimiter

    while (body[position] === 0x0d || body[position] === 0x0a) position++;
    const headerEnd = indexOfBytes(body, crlfcrlf, position);
    if (headerEnd < 0) break;

    const headerText = decodeAscii(body.subarray(position, headerEnd));
    const contentStart = headerEnd + crlfcrlf.length;
    const next = indexOfBytes(body, delimiter, contentStart);
    if (next < 0) break;

    let contentEnd = next;
    if (contentEnd >= 2 && body[contentEnd - 2] === 0x0d && body[contentEnd - 1] === 0x0a) {
      contentEnd -= 2;
    }
    if (contentEnd >= contentStart) {
      parts.push({
        bytes: body.slice(contentStart, contentEnd),
        transferSyntaxUID: transferSyntaxFromHeaders(headerText),
      });
    }
    cursor = next;
  }

  if (!parts.length) {
    return [{ bytes: new Uint8Array(body), transferSyntaxUID: transferSyntaxFromHeaders(contentType) }];
  }
  return parts;
}

/* -------------------------------------------------------------------------- */
/* Network helpers                                                            */
/* -------------------------------------------------------------------------- */

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchWithRetry(
  url: string,
  init: RequestInit = {},
  retries = 3,
  signal?: AbortSignal,
): Promise<Response> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      const response = await fetch(url, { ...init, signal });
      if (!response.ok) {
        throw new Error(`DICOMweb request failed (${response.status}) for ${url}`);
      }
      return response;
    } catch (error) {
      lastError = error;
      if (signal?.aborted) throw error;
      if (attempt === retries) break;
      await delay(250 * Math.pow(2, attempt));
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

async function mapWithConcurrency<T, R>(
  items: T[],
  limit: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let nextIndex = 0;
  const run = async () => {
    for (;;) {
      const index = nextIndex++;
      if (index >= items.length) return;
      results[index] = await worker(items[index], index);
    }
  };
  const workers = Math.min(Math.max(1, limit), items.length);
  await Promise.all(Array.from({ length: workers }, () => run()));
  return results;
}

function joinUrl(base: string, path: string): string {
  return `${base.replace(/\/+$/, '')}/${path.replace(/^\/+/, '')}`;
}

function uidPath(uid: string): string {
  return encodeURIComponent(uid);
}

/* -------------------------------------------------------------------------- */
/* Frame fetching                                                             */
/* -------------------------------------------------------------------------- */

interface FrameFetcher {
  getFrame: (frameIndex: number) => Promise<FramePart>;
  prefetch: () => Promise<void>;
}

function createFrameFetcher(
  baseUrl: string,
  studyInstanceUID: string,
  seriesInstanceUID: string,
  sopInstanceUID: string,
  numberOfFrames: number,
  header: SliceHeaderMetadata,
  signal?: AbortSignal,
  onProgress?: IngestProgressCallback,
): FrameFetcher {
  const cache = new Map<number, Promise<FramePart>>();
  let completedFrames = 0;
  let rangeAttempt: Promise<void> | null = null;

  const frameUrl = (frameNumber: number) =>
    joinUrl(
      baseUrl,
      `studies/${uidPath(studyInstanceUID)}/series/${uidPath(seriesInstanceUID)}/instances/${uidPath(sopInstanceUID)}/frames/${frameNumber}`,
    );

  const fetchSingleFrame = async (frameIndex: number): Promise<FramePart> => {
    const response = await fetchWithRetry(
      frameUrl(frameIndex + 1),
      { headers: { Accept: 'multipart/related; type="application/octet-stream"' } },
      3,
      signal,
    );
    const contentType = response.headers.get('content-type') ?? '';
    const body = new Uint8Array(await response.arrayBuffer());
    const parts = parseMultipartRelated(body, contentType);
    const part = parts[0];
    if (!part) throw new Error(`Empty frame response for ${sopInstanceUID}`);
    if (part.transferSyntaxUID) header.transferSyntaxUID = part.transferSyntaxUID;
    completedFrames++;
    onProgress?.({
      phase: 'Downloading DICOMweb frames',
      processed: completedFrames,
      total: numberOfFrames,
      fileName: sopInstanceUID,
    });
    return part;
  };

  const getFrame = (frameIndex: number): Promise<FramePart> => {
    let promise = cache.get(frameIndex);
    if (!promise) {
      promise = fetchSingleFrame(frameIndex);
      cache.set(frameIndex, promise);
    }
    return promise;
  };

  const tryRangeFetch = async (): Promise<void> => {
    if (numberOfFrames <= 1) return;
    const url = joinUrl(
      baseUrl,
      `studies/${uidPath(studyInstanceUID)}/series/${uidPath(seriesInstanceUID)}/instances/${uidPath(sopInstanceUID)}/frames/1-${numberOfFrames}`,
    );
    try {
      // Some static DICOMweb stores (including CloudFront) reject frame ranges.
      // A single no-retry probe keeps the fallback cheap.
      const response = await fetchWithRetry(
        url,
        { headers: { Accept: 'multipart/related; type="application/octet-stream"' } },
        0,
        signal,
      );
      const contentType = response.headers.get('content-type') ?? '';
      const body = new Uint8Array(await response.arrayBuffer());
      const parts = parseMultipartRelated(body, contentType);
      if (parts.length !== numberOfFrames) return;
      const firstSyntax = parts.find((part) => part.transferSyntaxUID)?.transferSyntaxUID;
      if (firstSyntax) header.transferSyntaxUID = firstSyntax;
      parts.forEach((part, index) => cache.set(index, Promise.resolve(part)));
      completedFrames = parts.length;
    } catch {
      // Fall back to one request per frame with bounded concurrency.
    }
  };

  return {
    getFrame: async (frameIndex: number) => {
      const part = await getFrame(frameIndex);
      if (!part) throw new Error(`Frame ${frameIndex + 1} missing for ${sopInstanceUID}`);
      return part;
    },
    prefetch: async () => {
      if (!rangeAttempt) rangeAttempt = tryRangeFetch();
      await rangeAttempt;
      const missing: number[] = [];
      for (let i = 0; i < numberOfFrames; i++) {
        if (!cache.has(i)) missing.push(i);
      }
      await mapWithConcurrency(missing, 6, async (frameIndex) => {
        try {
          await getFrame(frameIndex);
        } catch {
          // The volume builder keeps failed slices as zeros.
        }
      });
    },
  };
}

function makePixelGetter(
  fetcher: FrameFetcher,
  header: SliceHeaderMetadata,
): (frameIndex: number) => Promise<Uint8Array> {
  return async (frameIndex: number) => {
    const part = await fetcher.getFrame(frameIndex);
    const transferSyntaxUID = part.transferSyntaxUID ?? header.transferSyntaxUID;
    header.transferSyntaxUID = transferSyntaxUID;
    return decodeFrameBytes({
      bytes: part.bytes,
      transferSyntaxUID,
      rows: header.rows,
      columns: header.columns,
      bitsAllocated: header.bitsAllocated,
      bitsStored: header.bitsStored,
      highBit: header.highBit,
      samplesPerPixel: header.samplesPerPixel,
      pixelRepresentation: header.pixelRepresentation,
      photometricInterpretation: header.photometricInterpretation,
    });
  };
}

/* -------------------------------------------------------------------------- */
/* Series / study loading                                                     */
/* -------------------------------------------------------------------------- */

interface SeriesDescriptor {
  seriesInstanceUID: string;
  modality: string;
  seriesNumber: number;
  description: string;
  instanceCount: number;
}

function isVolumetricModality(modality: string): boolean {
  return ['CT', 'PT', 'MR', 'SEG', 'RTDOSE'].includes(modality.toUpperCase());
}

function isLocalizerSeries(descriptor: SeriesDescriptor): boolean {
  if (descriptor.modality === 'SEG') return false;
  const text = descriptor.description.toLowerCase();
  if (/(localizer|localiser|scout|topogram|survey|scano|scanogram)/.test(text)) {
    return true;
  }
  // A one-image CT/MR "series" is almost always a scout or dose report.
  if (
    descriptor.instanceCount > 0 &&
    descriptor.instanceCount <= 1 &&
    (descriptor.modality === 'CT' || descriptor.modality === 'MR')
  ) {
    return true;
  }
  return false;
}

async function fetchSeriesDescriptors(
  baseUrl: string,
  studyInstanceUID: string,
  signal?: AbortSignal,
): Promise<SeriesDescriptor[]> {
  const url = joinUrl(
    baseUrl,
    `studies/${uidPath(studyInstanceUID)}/series?includefield=00080060,0020000E,00200011,0008103E,00201208`,
  );
  const response = await fetchWithRetry(
    url,
    { headers: { Accept: 'application/dicom+json' } },
    3,
    signal,
  );
  const json = (await response.json()) as DicomJson[];
  if (!Array.isArray(json)) return [];

  return json
    .map((series) => ({
      seriesInstanceUID: tagString(series, '0020000e') ?? '',
      modality: tagString(series, '00080060') ?? '',
      seriesNumber: tagNumber(series, '00200011') ?? 0,
      description: tagString(series, '0008103e') ?? '',
      instanceCount: tagNumber(series, '00201208') ?? 0,
    }))
    .filter(
      (series) =>
        series.seriesInstanceUID.length > 0 &&
        isVolumetricModality(series.modality) &&
        !isLocalizerSeries(series),
    )
    .sort((a, b) => a.seriesNumber - b.seriesNumber);
}

async function fetchSeriesMetadata(
  baseUrl: string,
  studyInstanceUID: string,
  seriesInstanceUID: string,
  signal?: AbortSignal,
): Promise<DicomJson[]> {
  const url = joinUrl(
    baseUrl,
    `studies/${uidPath(studyInstanceUID)}/series/${uidPath(seriesInstanceUID)}/metadata`,
  );
  const response = await fetchWithRetry(
    url,
    { headers: { Accept: 'application/dicom+json' } },
    3,
    signal,
  );
  const json = (await response.json()) as DicomJson[];
  return Array.isArray(json) ? json : [];
}

interface SeriesLoadResult {
  volume: VolumeData | null;
  metadata: DicomJson | null;
}

async function loadSeriesVolume(
  baseUrl: string,
  studyInstanceUID: string,
  series: SeriesDescriptor,
  signal?: AbortSignal,
  onProgress?: IngestProgressCallback,
  startTimeMs = Date.now(),
): Promise<SeriesLoadResult> {
  let metadataList: DicomJson[];
  try {
    metadataList = await fetchSeriesMetadata(
      baseUrl,
      studyInstanceUID,
      series.seriesInstanceUID,
      signal,
    );
  } catch {
    return { volume: null, metadata: null };
  }
  if (!metadataList.length) return { volume: null, metadata: null };

  const headerSlices: HeaderSlice[] = [];
  const fetchers: FrameFetcher[] = [];

  for (const meta of metadataList) {
    const sopInstanceUID = tagString(meta, '00080018') ?? '';
    if (!sopInstanceUID) continue;
    const header = parseHeaderFromMetadata(meta, sopInstanceUID, series.description);
    const numberOfFrames = Math.max(1, Math.round(tagNumber(meta, '00280008') ?? 1));
    const fetcher = createFrameFetcher(
      baseUrl,
      studyInstanceUID,
      series.seriesInstanceUID,
      sopInstanceUID,
      numberOfFrames,
      header,
      signal,
      onProgress,
    );
    fetchers.push(fetcher);

    const perFramePositions = extractPerFramePositions(meta, numberOfFrames);
    if (perFramePositions.length === numberOfFrames) {
      const segmentNumbers =
        header.modality === 'SEG' ? perFrameSegmentNumbers(meta, numberOfFrames) : [];
      const originalBitsAllocated = header.bitsAllocated;

      // Multi-segment SEG objects repeat the same spatial position for each
      // segment. Group those frames and combine them into one labelled slice.
      const positionGroups = new Map<string, number[]>();
      for (let frame = 0; frame < numberOfFrames; frame++) {
        const position = perFramePositions[frame];
        const key = position.map((value) => value.toFixed(2)).join(',');
        const group = positionGroups.get(key);
        if (group) group.push(frame);
        else positionGroups.set(key, [frame]);
      }

      let groupIndex = 0;
      for (const frameIndices of positionGroups.values()) {
        const frameHeader: SliceHeaderMetadata = {
          ...header,
          id: `${header.id}:group:${groupIndex + 1}`,
          sopInstanceUID: `${header.sopInstanceUID}:${groupIndex + 1}`,
          instanceNumber: groupIndex + 1,
          imagePositionPatient: perFramePositions[frameIndices[0]],
        };
        groupIndex++;

        let getPixels: (frameIndex: number) => Promise<Uint8Array>;
        if (header.modality === 'SEG') {
          // Emit per-voxel segment numbers instead of 1-bit packed masks, so
          // multiple segments sharing a plane can be represented losslessly.
          frameHeader.bitsAllocated = 8;
          frameHeader.bitsStored = 8;
          frameHeader.highBit = 7;
          frameHeader.pixelRepresentation = 0;
          const bytesPerSample = Math.max(1, Math.ceil(originalBitsAllocated / 8));
          const decodeGetter = makePixelGetter(fetcher, header);
          getPixels = async () => {
            const out = new Uint8Array(frameHeader.rows * frameHeader.columns);
            for (const frameIndex of frameIndices) {
              const bytes = await decodeGetter(frameIndex);
              const segment = segmentNumbers[frameIndex] ?? 1;
              for (let i = 0; i < out.length; i++) {
                let present: boolean;
                if (originalBitsAllocated === 1) {
                  present = (((bytes[i >> 3] ?? 0) >> (i & 7)) & 1) !== 0;
                } else {
                  const offset = i * bytesPerSample;
                  present = (bytes[offset] ?? 0) !== 0;
                  for (let b = 1; b < bytesPerSample && !present; b++) {
                    present = (bytes[offset + b] ?? 0) !== 0;
                  }
                }
                if (present && segment > out[i]) out[i] = segment;
              }
            }
            return out;
          };
        } else {
          getPixels = makePixelGetter(fetcher, frameHeader);
        }

        headerSlices.push({
          header: frameHeader,
          numberOfFrames: 1,
          getPixels,
        });
      }
    } else {
      const getPixels = makePixelGetter(fetcher, header);
      headerSlices.push({
        header,
        numberOfFrames,
        getPixels,
      });
    }
  }

  if (!headerSlices.length) return { volume: null, metadata: metadataList[0] };

  // Prefetch frames with bounded concurrency; each instance caches its frames.
  let prefetched = 0;
  await mapWithConcurrency(fetchers, 6, async (fetcher) => {
    try {
      await fetcher.prefetch();
    } catch {
      // Keep going; the volume builder tolerates individual failed slices.
    }
    prefetched++;
    onProgress?.({
      phase: 'Downloading DICOMweb frames',
      processed: prefetched,
      total: fetchers.length,
    });
  });

  const modality = headerSlices[0].header.modality;
  const description = series.description || headerSlices[0].header.seriesDescription;
  const modalityLabel =
    modality === 'PT'
      ? 'FDG PET SUVbw'
      : modality === 'SEG'
        ? 'Segmentation'
        : modality === 'RTDOSE'
          ? 'RT Dose'
          : modality;
  const label = [modalityLabel, description].filter(Boolean).join(' · ');

  try {
    const volume = await buildVolumeFromHeaderSlices(headerSlices, {
      label,
      startTimeMs,
    });
    if (volume && volume.modality === 'SEG') {
      const labels = segmentLabelsFromMetadata(metadataList[0]);
      if (labels?.length) volume.segmentLabels = labels;
    }
    return { volume, metadata: metadataList[0] };
  } catch {
    return { volume: null, metadata: metadataList[0] };
  }
}

export interface LoadDicomWebStudyOptions {
  baseUrl?: string;
  signal?: AbortSignal;
  onProgress?: IngestProgressCallback;
  seriesConcurrency?: number;
}

/**
 * Load a study from a DICOMweb (QIDO-RS + WADO-RS) endpoint.
 * Series metadata and frames are fetched with bounded concurrency (6 by default).
 */
export async function loadDicomWebStudy(
  studyInstanceUID: string,
  options: LoadDicomWebStudyOptions = {},
): Promise<StudyCollection> {
  const started = Date.now();
  const baseUrl = options.baseUrl ?? DEFAULT_DICOMWEB_BASE_URL;
  const onProgress = options.onProgress;

  onProgress?.({
    phase: 'Fetching DICOMweb series',
    processed: 0,
    total: 1,
  });
  const seriesList = await fetchSeriesDescriptors(baseUrl, studyInstanceUID, options.signal);
  onProgress?.({
    phase: 'Fetching DICOMweb series',
    processed: 1,
    total: 1,
  });

  const concurrency = Math.max(1, options.seriesConcurrency ?? 6);
  let completed = 0;
  const results = await mapWithConcurrency(seriesList, concurrency, async (series) => {
    const result = await loadSeriesVolume(
      baseUrl,
      studyInstanceUID,
      series,
      options.signal,
      onProgress,
      started,
    );
    completed++;
    onProgress?.({
      phase: 'Assembling DICOMweb volumes',
      processed: completed,
      total: seriesList.length,
    });
    return result;
  });

  const volumes: VolumeData[] = [];
  let firstMetadata: DicomJson | null = null;
  for (const result of results) {
    if (result.metadata && !firstMetadata) firstMetadata = result.metadata;
    if (result.volume) volumes.push(result.volume);
  }

  const collection: StudyCollection = {
    studyInstanceUID:
      (firstMetadata ? tagString(firstMetadata, '0020000d') : undefined) ?? studyInstanceUID,
    patientName: firstMetadata ? (tagString(firstMetadata, '00100010') ?? '') : '',
    patientId: firstMetadata ? (tagString(firstMetadata, '00100020') ?? '') : '',
    studyDate: firstMetadata ? (tagString(firstMetadata, '00080020') ?? '') : '',
    studyDescription: firstMetadata ? (tagString(firstMetadata, '00081030') ?? '') : '',
    volumes,
  };
  return collection;
}

/* -------------------------------------------------------------------------- */
/* Zipped DICOMweb URL                                                        */
/* -------------------------------------------------------------------------- */

export interface LoadDicomZipUrlOptions {
  onProgress?: IngestProgressCallback;
  signal?: AbortSignal;
}

export function isDicomWebShowcaseStudy(studyInstanceUID: string): boolean {
  return SHOWCASE_DICOMWEB_STUDIES.some(
    (study) => study.studyInstanceUID === studyInstanceUID,
  );
}

/**
 * Stream a remote ZIP archive, extract candidate DICOM buffers with fflate, and
 * assemble them into a StudyCollection.
 */
export async function loadDicomZipUrl(
  url: string,
  options: IngestProgressCallback | LoadDicomZipUrlOptions = {},
): Promise<StudyCollection> {
  const opts: LoadDicomZipUrlOptions =
    typeof options === 'function' ? { onProgress: options } : options;

  const response = await fetchWithRetry(
    url,
    { headers: { Accept: 'application/zip,application/octet-stream,*/*' } },
    3,
    opts.signal,
  );

  const totalBytes = Number(response.headers.get('content-length') ?? 0) || 0;
  let zipBytes: Uint8Array;

  if (response.body) {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        received += value.length;
        opts.onProgress?.({
          phase: 'Downloading ZIP archive',
          processed: received,
          total: totalBytes || received,
        });
      }
    }
    zipBytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      zipBytes.set(chunk, offset);
      offset += chunk.length;
    }
  } else {
    zipBytes = new Uint8Array(await response.arrayBuffer());
  }

  opts.onProgress?.({
    phase: 'Extracting ZIP archive',
    processed: zipBytes.length,
    total: zipBytes.length,
  });

  const buffers: DicomBufferInput[] = await extractZipBuffers(zipBytes, opts.onProgress);
  return assembleVolumesFromBuffers(buffers, opts.onProgress);
}
