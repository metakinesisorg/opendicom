import dicomParser from 'dicom-parser';

import { buildVolumeGeometry, vec3Cross, vec3Dot, vec3Normalize } from '../core/math';
import type {
  Modality,
  PetSliceMetadata,
  SliceHeaderMetadata,
  StudyCollection,
  Vec3,
  VolumeData,
  VolumeGeometry,
} from '../core/types';
import { decodePixelData, TRANSFER_SYNTAX } from './codecs';
import { parseLocalDicomSegVolume } from './dicomSeg';
import { computePetSuvFactor, parseDicomTimeToSeconds } from './petSuv';
import { refineThickSliceVolume } from './thickSliceRefine';

/* -------------------------------------------------------------------------- */
/* Public types                                                               */
/* -------------------------------------------------------------------------- */

export interface IngestProgress {
  phase: string;
  processed: number;
  total: number;
  fileName?: string;
}

export type IngestProgressCallback = (progress: IngestProgress) => void;

export interface DicomBufferInput {
  fileName: string;
  data: ArrayBuffer | Uint8Array;
}

export type DicomFileInput =
  | DicomBufferInput
  | { name?: string; fileName?: string; data?: ArrayBuffer | Uint8Array; buffer?: ArrayBuffer | Uint8Array };

export interface HeaderSlice {
  header: SliceHeaderMetadata;
  numberOfFrames?: number;
  /** Returns decoded stored pixels (little-endian) for a frame. */
  getPixels: (frameIndex: number) => Promise<Uint8Array>;
}

export interface VolumeBuildOptions {
  label?: string;
  studyDescription?: string;
  startTimeMs?: number;
}

interface DicomElementLike {
  tag?: string;
  vr?: string;
  dataOffset?: number;
  length?: number;
  items?: Array<{ dataSet?: ExtendedDataSet }>;
  basicOffsetTable?: number[];
  fragments?: Array<{ offset: number; position: number; length: number }>;
}

interface ExtendedDataSet {
  byteArray: Uint8Array;
  elements: Record<string, DicomElementLike | undefined>;
  warnings?: string[];
  string(tag: string, index?: number): string | undefined;
  uint16(tag: string, index?: number): number | undefined;
  int16(tag: string, index?: number): number | undefined;
  floatString(tag: string, index?: number): number | undefined;
}

interface ParsedSlice {
  fileName: string;
  header: SliceHeaderMetadata;
  dataSet: ExtendedDataSet;
  numberOfFrames: number;
}

/* -------------------------------------------------------------------------- */
/* File filtering                                                             */
/* -------------------------------------------------------------------------- */

const IGNORED_EXTENSIONS = new Set([
  '.txt',
  '.xml',
  '.pdf',
  '.exe',
  '.dll',
  '.zip',
  '.gz',
  '.tar',
  '.7z',
  '.rar',
  '.json',
  '.html',
  '.htm',
  '.css',
  '.js',
  '.map',
  '.log',
  '.db',
  '.ini',
  '.csv',
]);

const IGNORED_BASENAMES = new Set(['.ds_store', 'thumbs.db', 'dicomdir', 'desktop.ini', 'license', 'readme']);

const DICOM_EXTENSIONS = new Set(['.dcm', '.dicom', '.ima', '.img', '.raw']);

export function isIgnoredFileName(fileName: string): boolean {
  const normalized = (fileName || '').replace(/\\/g, '/');
  const base = normalized.slice(normalized.lastIndexOf('/') + 1);
  if (!base) return true;
  if (base.startsWith('._')) return true; // AppleDouble resource fork
  if (base.startsWith('.')) return true;
  const lower = base.toLowerCase();
  if (IGNORED_BASENAMES.has(lower)) return true;
  const dot = lower.lastIndexOf('.');
  if (dot >= 0 && IGNORED_EXTENSIONS.has(lower.slice(dot))) return true;
  return false;
}

function asBytes(input: ArrayBuffer | Uint8Array): Uint8Array {
  return input instanceof Uint8Array ? input : new Uint8Array(input);
}

const KNOWN_VR = new Set([
  'AE', 'AS', 'AT', 'CS', 'DA', 'DS', 'DT', 'FD', 'FL', 'IS', 'LO', 'LT',
  'OB', 'OD', 'OF', 'OL', 'OV', 'OW', 'PN', 'SH', 'SL', 'SQ', 'SS', 'ST',
  'SV', 'TM', 'UC', 'UI', 'UL', 'UN', 'UR', 'US', 'UT', 'UV',
]);

function hasDicmPreamble(bytes: Uint8Array): boolean {
  return (
    bytes.length >= 132 &&
    bytes[128] === 0x44 &&
    bytes[129] === 0x49 &&
    bytes[130] === 0x43 &&
    bytes[131] === 0x4d
  );
}

function looksExplicitVr(bytes: Uint8Array): boolean {
  if (bytes.length < 8) return false;
  const vr = String.fromCharCode(bytes[4], bytes[5]);
  return KNOWN_VR.has(vr);
}

function hasZeroPreamble(bytes: Uint8Array): boolean {
  if (bytes.length < 140) return false;
  for (let i = 0; i < 128; i++) {
    if (bytes[i] !== 0) return false;
  }
  return true;
}

function looksLikeDicomDatasetAt(bytes: Uint8Array, offset: number): boolean {
  if (bytes.length < offset + 8) return false;
  const group = bytes[offset] | (bytes[offset + 1] << 8);
  const element = bytes[offset + 2] | (bytes[offset + 3] << 8);
  if (
    group < 0x0008 ||
    group > 0x7fe0 ||
    (group & 1) !== 0 ||
    element > 0xfffe
  ) {
    return false;
  }

  const vr = String.fromCharCode(bytes[offset + 4], bytes[offset + 5]);
  if (KNOWN_VR.has(vr)) return true;

  const length =
    bytes[offset + 4] |
    (bytes[offset + 5] << 8) |
    (bytes[offset + 6] << 16) |
    (bytes[offset + 7] << 24);
  if (length >= 0 && length <= bytes.length - offset) return true;
  return (bytes[offset + 4] === 0xff && bytes[offset + 5] === 0xff) || bytes[offset + 4] === 0xfe;
}

/**
 * Fast, conservative DICOM sniffing. Supports Part-10 files *and* headerless
 * legacy DICOMs that are missing the 128-byte preamble / Group 0002 metadata.
 */
export function isLikelyDicomFile(
  buffer: ArrayBuffer | Uint8Array,
  fileName = '',
): boolean {
  if (fileName && isIgnoredFileName(fileName)) return false;
  const bytes = asBytes(buffer);
  if (bytes.length < 8) return false;

  if (hasDicmPreamble(bytes)) return true;

  // Cheap magic guard against common non-DICOM containers.
  if (
    (bytes[0] === 0x50 && bytes[1] === 0x4b) || // ZIP
    (bytes[0] === 0x1f && bytes[1] === 0x8b) || // gzip
    (bytes[0] === 0x25 && bytes[1] === 0x50) || // PDF
    (bytes[0] === 0x89 && bytes[1] === 0x50) || // PNG
    (bytes[0] === 0xff && bytes[1] === 0xd8)    // JPEG
  ) {
    return false;
  }

  // Headerless legacy DICOM: the dataset starts at byte 0, or after a blank
  // 128-byte preamble that lacks the "DICM" magic.
  if (looksLikeDicomDatasetAt(bytes, 0)) return true;
  if (hasZeroPreamble(bytes) && looksLikeDicomDatasetAt(bytes, 132)) return true;

  const lower = fileName.toLowerCase();
  const dot = lower.lastIndexOf('.');
  const ext = dot >= 0 ? lower.slice(dot) : '';
  if (DICOM_EXTENSIONS.has(ext) && bytes.length > 128) {
    // Last-resort extension hint for exotic vendor files.
    const ascii = String.fromCharCode(bytes[128], bytes[129], bytes[130], bytes[131]);
    if (ascii === 'DICM') return true;
  }
  return false;
}

/* -------------------------------------------------------------------------- */
/* DICOM parsing                                                              */
/* -------------------------------------------------------------------------- */

function parseDicomWithFallbacks(bytes: Uint8Array): ExtendedDataSet {
  const parser: any = dicomParser;
  const part10 = hasDicmPreamble(bytes);
  const datasetOffset =
    !part10 && hasZeroPreamble(bytes) && looksLikeDicomDatasetAt(bytes, 132) ? 132 : 0;
  const payload = datasetOffset > 0 ? bytes.subarray(datasetOffset) : bytes;
  const attempts: Array<Record<string, unknown> | undefined> = part10
    ? [undefined]
    : looksExplicitVr(payload)
      ? [{ TransferSyntaxUID: TRANSFER_SYNTAX.explicitLittleEndian }, { TransferSyntaxUID: TRANSFER_SYNTAX.implicitLittleEndian }]
      : [{ TransferSyntaxUID: TRANSFER_SYNTAX.implicitLittleEndian }, { TransferSyntaxUID: TRANSFER_SYNTAX.explicitLittleEndian }];

  let lastError: unknown;
  for (const options of attempts) {
    try {
      return parser.parseDicom(payload, options) as ExtendedDataSet;
    } catch (error) {
      lastError = error;
      const partial = (error as { dataSet?: ExtendedDataSet } | undefined)?.dataSet;
      if (partial) return partial;
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError ?? 'Failed to parse DICOM'));
}

export function parseDicomDataset(buffer: ArrayBuffer | Uint8Array): ExtendedDataSet {
  return parseDicomWithFallbacks(asBytes(buffer));
}

function readString(ds: ExtendedDataSet, tag: string): string | undefined {
  const value = ds.string(tag);
  return value === undefined || value === '' ? undefined : value;
}

function readFloat(ds: ExtendedDataSet, tag: string): number | undefined {
  const value = ds.floatString(tag);
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function readUint16(ds: ExtendedDataSet, tag: string): number | undefined {
  const value = ds.uint16(tag);
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function readRawText(ds: ExtendedDataSet, tag: string): string | undefined {
  const element = ds.elements[tag];
  if (!element || element.dataOffset === undefined) return undefined;
  const length = element.length;
  if (typeof length !== 'number' || !Number.isFinite(length) || length <= 0 || length === 0xffffffff) {
    return undefined;
  }
  const start = element.dataOffset;
  const end = Math.min(ds.byteArray.length, start + length);
  if (end <= start) return undefined;
  let text = '';
  for (let i = start; i < end; i++) {
    const code = ds.byteArray[i];
    if (code !== 0) text += String.fromCharCode(code);
  }
  return text.trim() || undefined;
}

function readPrivateNumber(ds: ExtendedDataSet, tag: string): number | undefined {
  const direct = readFloat(ds, tag);
  if (direct !== undefined) return direct;
  const raw = readRawText(ds, tag);
  if (!raw) return undefined;
  const parsed = Number.parseFloat(raw);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function readDsNumbers(value: string | undefined, fallback: number[]): number[] {
  if (!value) return fallback.slice();
  const parsed = value
    .split('\\')
    .map((part) => Number.parseFloat(part.trim()))
    .filter((n) => Number.isFinite(n));
  return parsed.length ? parsed : fallback.slice();
}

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

function firstSequenceItem(ds: ExtendedDataSet, tag: string): ExtendedDataSet | undefined {
  const element = ds.elements[tag];
  return element?.items?.[0]?.dataSet;
}

function parsePetMetadata(ds: ExtendedDataSet, rescaleSlope: number, rescaleIntercept: number): PetSliceMetadata {
  const sequence = firstSequenceItem(ds, 'x00540016');
  const units = readString(ds, 'x00541001') ?? 'BQML';

  const totalDose =
    (sequence ? readFloat(sequence, 'x00181074') : undefined) ??
    readFloat(ds, 'x00181074');
  const halfLife =
    (sequence ? readFloat(sequence, 'x00181075') : undefined) ??
    readFloat(ds, 'x00181075');
  let startTime =
    (sequence ? readString(sequence, 'x00181072') : undefined) ??
    readString(ds, 'x00181072');
  const startDateTime =
    (sequence ? readString(sequence, 'x00181078') : undefined) ??
    readString(ds, 'x00181078');
  if (!startTime && startDateTime) {
    // RadiopharmaceuticalStartDateTime is DT (YYYYMMDDHHMMSS.frac)
    const match = /^\d{8}(\d{6}(?:\.\d+)?)$/.exec(startDateTime.trim());
    if (match) startTime = match[1];
  }

  const pet: PetSliceMetadata = {
    units,
    suvType: readString(ds, 'x00541006'),
    patientWeightKg: readFloat(ds, 'x00101030'),
    patientHeightM: readFloat(ds, 'x00101020'),
    patientSex: readString(ds, 'x00100040'),
    seriesTime: readString(ds, 'x00080031'),
    acquisitionTime: readString(ds, 'x00080032'),
    radiopharmaceuticalStartTime: startTime,
    radionuclideTotalDoseBq: totalDose,
    radionuclideHalfLifeSec: halfLife,
    decayCorrection: readString(ds, 'x00541102'),
    frameReferenceTimeMs: readFloat(ds, 'x00541300'),
    philipsSuvScaleFactor: readPrivateNumber(ds, 'x70531000'),
    philipsActivityScaleFactor: readPrivateNumber(ds, 'x70531009'),
  };

  const result = computePetSuvFactor(pet, rescaleSlope, rescaleIntercept);
  if (result.warning) pet.suvWarning = result.warning;
  return pet;
}

export function parseSliceHeaderFromDataset(
  dataSet: ExtendedDataSet,
  fileName: string,
): SliceHeaderMetadata {
  const rows = readUint16(dataSet, 'x00280010') ?? 0;
  const columns = readUint16(dataSet, 'x00280011') ?? 0;
  const bitsAllocated = readUint16(dataSet, 'x00280100') ?? 16;
  const bitsStored = readUint16(dataSet, 'x00280101') ?? bitsAllocated;
  const highBit = readUint16(dataSet, 'x00280102') ?? Math.max(0, bitsStored - 1);
  const pixelRepresentation = (readUint16(dataSet, 'x00280103') ?? 0) === 1 ? 1 : 0;
  const samplesPerPixel = readUint16(dataSet, 'x00280002') ?? 1;
  const modality = normalizeModality(readString(dataSet, 'x00080060'));

  const pixelSpacing = readDsNumbers(readString(dataSet, 'x00280030'), [1, 1]);
  const iop = readDsNumbers(readString(dataSet, 'x00200037'), [1, 0, 0, 0, 1, 0]);
  const ipp = readDsNumbers(readString(dataSet, 'x00200032'), [0, 0, 0]);
  const sliceThickness = readFloat(dataSet, 'x00180050') ?? 1;

  const rescaleIntercept = readFloat(dataSet, 'x00281052') ?? 0;
  const rescaleSlope = readFloat(dataSet, 'x00281053') ?? 1;

  const pixelData = dataSet.elements['x7fe00010'];
  let pixelDataLength = pixelData?.length ?? -1;
  if (pixelDataLength === 0xffffffff || pixelDataLength < 0) {
    pixelDataLength =
      pixelData?.dataOffset !== undefined
        ? Math.max(0, dataSet.byteArray.length - pixelData.dataOffset)
        : -1;
  }

  const header: SliceHeaderMetadata = {
    id: `${readString(dataSet, 'x0020000e') ?? 'series'}:${readString(dataSet, 'x00080018') ?? fileName}`,
    fileName,
    studyInstanceUID: readString(dataSet, 'x0020000d') ?? '',
    seriesInstanceUID: readString(dataSet, 'x0020000e') ?? '',
    sopInstanceUID: readString(dataSet, 'x00080018') ?? '',
    frameOfReferenceUID: readString(dataSet, 'x00200052') ?? '',
    modality,
    patientName: readString(dataSet, 'x00100010') ?? '',
    patientId: readString(dataSet, 'x00100020') ?? '',
    studyDate: readString(dataSet, 'x00080020') ?? '',
    studyDescription: readString(dataSet, 'x00081030') ?? '',
    seriesDescription: readString(dataSet, 'x0008103e') ?? '',
    seriesNumber: readFloat(dataSet, 'x00200011') ?? 0,
    instanceNumber: readFloat(dataSet, 'x00200013') ?? 0,
    rows,
    columns,
    bitsAllocated,
    bitsStored,
    highBit,
    pixelRepresentation,
    samplesPerPixel,
    photometricInterpretation: readString(dataSet, 'x00280004') ?? 'MONOCHROME2',
    transferSyntaxUID: readString(dataSet, 'x00020010') ?? TRANSFER_SYNTAX.implicitLittleEndian,
    pixelSpacing: [pixelSpacing[0] ?? 1, pixelSpacing[1] ?? 1],
    sliceThickness,
    imagePositionPatient: [ipp[0] ?? 0, ipp[1] ?? 0, ipp[2] ?? 0],
    imageOrientationPatient: [
      iop[0] ?? 1,
      iop[1] ?? 0,
      iop[2] ?? 0,
      iop[3] ?? 0,
      iop[4] ?? 1,
      iop[5] ?? 0,
    ],
    rescaleSlope: rescaleSlope !== 0 ? rescaleSlope : 1,
    rescaleIntercept,
    windowCenter: readFloat(dataSet, 'x00281050') ?? 40,
    windowWidth: readFloat(dataSet, 'x00281051') ?? 400,
    pixelDataOffset: pixelData?.dataOffset ?? -1,
    pixelDataLength,
  };

  if (modality === 'PT') {
    header.pet = parsePetMetadata(dataSet, header.rescaleSlope, header.rescaleIntercept);
  }
  return header;
}

export function parseSliceHeader(
  buffer: ArrayBuffer | Uint8Array,
  fileName = 'dicom',
): SliceHeaderMetadata {
  const dataSet = parseDicomDataset(buffer);
  return parseSliceHeaderFromDataset(dataSet, fileName);
}

/* -------------------------------------------------------------------------- */
/* Volume assembly                                                            */
/* -------------------------------------------------------------------------- */

function sliceNormal(header: SliceHeaderMetadata): Vec3 {
  const [rx, ry, rz, cx, cy, cz] = header.imageOrientationPatient;
  const normal = vec3Cross([rx, ry, rz], [cx, cy, cz]);
  return vec3Normalize(normal);
}

function sliceProjection(header: SliceHeaderMetadata, normal: Vec3): number {
  return vec3Dot(header.imagePositionPatient, normal);
}

function stackSignature(header: SliceHeaderMetadata): string {
  const rounded = header.imageOrientationPatient
    .map((v) => Math.round(v * 1000) / 1000)
    .join(',');
  return `${header.rows}x${header.columns}|${rounded}`;
}

function median(values: number[]): number {
  if (!values.length) return NaN;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
}

const LOCALIZER_DESCRIPTION = /(localizer|localiser|scout|topogram|survey|scano|scanogram)/i;

function isLocalizerSeriesGroup(group: ParsedSlice[]): boolean {
  const header = group[0]?.header;
  if (!header || header.modality === 'SEG') return false;
  const text = `${header.seriesDescription} ${header.studyDescription}`;
  return LOCALIZER_DESCRIPTION.test(text);
}

function filterDominantStack(slices: HeaderSlice[]): HeaderSlice[] {
  if (slices.length <= 1) return slices;
  const counts = new Map<string, number>();
  for (const slice of slices) {
    const key = stackSignature(slice.header);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  let dominant = '';
  let maxCount = 0;
  for (const [key, count] of counts) {
    if (count > maxCount) {
      dominant = key;
      maxCount = count;
    }
  }
  const filtered = slices.filter((slice) => stackSignature(slice.header) === dominant);
  return filtered.length ? filtered : slices;
}

function sortAndDedupeSlices(slices: HeaderSlice[]): {
  slices: HeaderSlice[];
  normal: Vec3;
  positions: number[];
} {
  const normal = sliceNormal(slices[0].header);
  const sorted = slices
    .map((slice) => ({ slice, position: sliceProjection(slice.header, normal) }))
    .sort((a, b) => a.position - b.position);

  const unique: HeaderSlice[] = [];
  const positions: number[] = [];
  for (const item of sorted) {
    if (positions.length && Math.abs(item.position - positions[positions.length - 1]) < 0.01) {
      continue; // duplicate/derived slice at the same physical location
    }
    unique.push(item.slice);
    positions.push(item.position);
  }
  return { slices: unique, normal, positions };
}

function readStoredValue(
  view: DataView,
  byteOffset: number,
  bitsAllocated: number,
  bitsStored: number,
  highBit: number,
  signed: boolean,
): number {
  let value = 0;
  if (bitsAllocated <= 8) {
    value = view.getUint8(byteOffset);
  } else if (bitsAllocated <= 16) {
    value = view.getUint16(byteOffset, true);
  } else {
    value = view.getUint32(byteOffset, true);
  }

  if (bitsStored < bitsAllocated) {
    const shift = Math.max(0, highBit - bitsStored + 1);
    const mask = bitsStored >= 32 ? 0xffffffff : Math.pow(2, bitsStored) - 1;
    value = Math.floor(value / Math.pow(2, shift)) & mask;
  }
  if (signed && bitsStored > 0) {
    const sign = Math.pow(2, bitsStored - 1);
    if (value >= sign) value -= Math.pow(2, bitsStored);
  }
  return value;
}

function fillSliceScalars(
  target: Float32Array | Int16Array | Uint8Array,
  baseIndex: number,
  bytes: Uint8Array,
  header: SliceHeaderMetadata,
  isSeg: boolean,
): void {
  const rows = header.rows;
  const columns = header.columns;
  const pixelCount = rows * columns;
  const samples = Math.max(1, header.samplesPerPixel);
  const bitsAllocated = Math.max(1, header.bitsAllocated);
  const bytesPerSample = Math.max(1, Math.ceil(bitsAllocated / 8));
  const needed = pixelCount * samples * bytesPerSample;
  if (bytes.length < needed && bitsAllocated !== 1) {
    // Decode partial/tolerant images rather than losing the entire slice.
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const slope = header.rescaleSlope;
  const intercept = header.rescaleIntercept;
  const petFactor = header.pet?.computedSuvFactor ?? 1;

  for (let i = 0; i < pixelCount; i++) {
    let raw = 0;
    if (bitsAllocated === 1) {
      const bitIndex = i * samples;
      raw = (bytes[bitIndex >> 3] >> (bitIndex & 7)) & 1;
    } else {
      const offset = i * samples * bytesPerSample;
      if (offset + bytesPerSample > bytes.length) break;
      raw = readStoredValue(
        view,
        offset,
        bitsAllocated,
        header.bitsStored,
        header.highBit,
        header.pixelRepresentation === 1,
      );
    }

    let value: number;
    if (isSeg) {
      value = raw;
    } else if (header.modality === 'PT') {
      value = (raw * slope + intercept) * petFactor;
    } else {
      value = raw * slope + intercept;
    }
    target[baseIndex + i] = value;
  }
}

function makePetCalibration(header: SliceHeaderMetadata): VolumeData['petCalibration'] | undefined {
  const pet = header.pet;
  if (!pet) return undefined;
  const halfLifeSec = pet.radionuclideHalfLifeSec && pet.radionuclideHalfLifeSec > 0
    ? pet.radionuclideHalfLifeSec
    : 6586.2;
  const decayFactor = pet.decayFactor && pet.decayFactor > 0 ? pet.decayFactor : 1;
  const decayMinutes =
    decayFactor !== 1 ? (-Math.log2(decayFactor) * halfLifeSec) / 60 : 0;
  return {
    units: pet.units,
    patientWeightKg: pet.patientWeightKg && pet.patientWeightKg > 0 ? pet.patientWeightKg : 70,
    injectedDoseMBq: (pet.radionuclideTotalDoseBq ?? 0) / 1e6,
    decayMinutes,
    halfLifeSec,
    suvFactor: pet.computedSuvFactor ?? 1,
    warning: pet.suvWarning,
  };
}

function chooseDefaultWindow(header: SliceHeaderMetadata): { center: number; width: number } {
  if (header.modality === 'PT') return { center: 5, width: 10 };
  if (header.modality === 'SEG') return { center: 1.5, width: 3 };
  const center = header.windowCenter;
  const width = header.windowWidth;
  if (Number.isFinite(center) && Number.isFinite(width) && width > 0) {
    return { center, width };
  }
  return header.modality === 'CT' ? { center: -500, width: 1500 } : { center: 500, width: 1000 };
}

/**
 * Build one VolumeData from a list of decoded-slice providers.
 *
 * The providers are sorted by spatial projection along the slice normal,
 * duplicate positions are removed, and the median inter-slice spacing is used
 * for the Z axis. Each provider can decode its own frame lazily, which keeps
 * memory low for large studies.
 */
export async function buildVolumeFromHeaderSlices(
  inputSlices: HeaderSlice[],
  options: VolumeBuildOptions = {},
): Promise<VolumeData> {
  const started = options.startTimeMs ?? Date.now();
  if (!inputSlices.length) throw new Error('No slices to assemble');

  const dominant = filterDominantStack(inputSlices);
  const firstHeader = dominant[0].header;
  const modality = firstHeader.modality;
  const isSeg = modality === 'SEG';

  // Multi-frame single-instance object (SEG / enhanced CT / MR).
  if (dominant.length === 1 && (dominant[0].numberOfFrames ?? 1) > 1) {
    const slice = dominant[0];
    const header = slice.header;
    const frames = Math.max(1, slice.numberOfFrames ?? 1);
    const nx = header.columns;
    const ny = header.rows;
    const nz = frames;
    const rowDir: Vec3 = [
      header.imageOrientationPatient[0],
      header.imageOrientationPatient[1],
      header.imageOrientationPatient[2],
    ];
    const colDir: Vec3 = [
      header.imageOrientationPatient[3],
      header.imageOrientationPatient[4],
      header.imageOrientationPatient[5],
    ];
    const sliceDir = vec3Normalize(vec3Cross(rowDir, colDir));
    const spacingZ = header.sliceThickness > 0 ? header.sliceThickness : 1;
    const geometry = buildVolumeGeometry(
      [nx, ny, nz],
      [header.pixelSpacing[1] || 1, header.pixelSpacing[0] || 1, spacingZ],
      header.imagePositionPatient,
      rowDir,
      colDir,
      sliceDir,
    ) as VolumeGeometry;

    const scalars = isSeg
      ? new Uint8Array(nx * ny * nz)
      : new Float32Array(nx * ny * nz);
    for (let frame = 0; frame < frames; frame++) {
      const bytes = await slice.getPixels(frame);
      fillSliceScalars(scalars as Float32Array | Int16Array | Uint8Array, frame * nx * ny, bytes, header, isSeg);
    }
    return finalizeVolume({
      header,
      geometry,
      scalars,
      sliceCount: frames,
      label: options.label,
      started,
    });
  }

  const { slices, normal, positions } = sortAndDedupeSlices(dominant);
  if (!slices.length) throw new Error('No valid slices after deduplication');

  const first = slices[0].header;
  const nx = first.columns;
  const ny = first.rows;
  const nz = slices.length;

  const diffs: number[] = [];
  for (let i = 1; i < positions.length; i++) {
    const diff = positions[i] - positions[i - 1];
    if (Number.isFinite(diff) && diff > 1e-4) diffs.push(diff);
  }
  const medianSpacing = median(diffs);
  const spacingZ =
    Number.isFinite(medianSpacing) && medianSpacing > 0
      ? medianSpacing
      : first.sliceThickness > 0
        ? first.sliceThickness
        : 1;

  const rowDir: Vec3 = [
    first.imageOrientationPatient[0],
    first.imageOrientationPatient[1],
    first.imageOrientationPatient[2],
  ];
  const colDir: Vec3 = [
    first.imageOrientationPatient[3],
    first.imageOrientationPatient[4],
    first.imageOrientationPatient[5],
  ];

  const geometry = buildVolumeGeometry(
    [nx, ny, nz],
    [first.pixelSpacing[1] || 1, first.pixelSpacing[0] || 1, spacingZ],
    first.imagePositionPatient,
    rowDir,
    colDir,
    normal,
  ) as VolumeGeometry;

  const scalars = isSeg
    ? new Uint8Array(nx * ny * nz)
    : new Float32Array(nx * ny * nz);

  const slicePlane = nx * ny;
  for (let z = 0; z < slices.length; z++) {
    const slice = slices[z];
    let bytes: Uint8Array;
    try {
      bytes = await slice.getPixels(0);
    } catch {
      // Keep the slice in the volume (as air/zero) rather than losing geometry.
      bytes = new Uint8Array(0);
    }
    fillSliceScalars(
      scalars as Float32Array | Int16Array | Uint8Array,
      z * slicePlane,
      bytes,
      slice.header,
      isSeg,
    );
  }

  return finalizeVolume({
    header: first,
    geometry,
    scalars,
    sliceCount: slices.length,
    label: options.label,
    started,
  });
}

function finalizeVolume(args: {
  header: SliceHeaderMetadata;
  geometry: VolumeGeometry;
  scalars: Float32Array | Int16Array | Uint8Array;
  sliceCount: number;
  label?: string;
  started: number;
}): VolumeData {
  const { header, geometry, scalars, sliceCount, label, started } = args;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < scalars.length; i++) {
    const v = scalars[i] as number;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!Number.isFinite(min)) min = 0;
  if (!Number.isFinite(max)) max = 0;

  const window = chooseDefaultWindow(header);
  const modalityLabel =
    header.modality === 'PT'
      ? 'FDG PET SUVbw'
      : header.modality === 'SEG'
        ? 'Segmentation'
        : header.seriesDescription || header.modality;
  const volumeLabel =
    label ??
    `${modalityLabel}${header.seriesNumber ? ` #${header.seriesNumber}` : ''}`;

  return refineThickSliceVolume({
    id: `${header.seriesInstanceUID || 'series'}:${header.sopInstanceUID || header.fileName}`,
    label: volumeLabel,
    modality: header.modality,
    studyInstanceUID: header.studyInstanceUID,
    seriesInstanceUID: header.seriesInstanceUID,
    studyDate: header.studyDate,
    patientName: header.patientName,
    patientId: header.patientId,
    geometry,
    scalars,
    scalarMin: min,
    scalarMax: max,
    defaultWindowCenter: window.center,
    defaultWindowWidth: window.width,
    petCalibration: header.modality === 'PT' ? makePetCalibration(header) : undefined,
    sliceCount,
    loadTimeMs: Math.max(0, Date.now() - started),
    transferSyntaxSummary: header.transferSyntaxUID,
  });
}

/* -------------------------------------------------------------------------- */
/* Buffered file ingestion                                                    */
/* -------------------------------------------------------------------------- */

function normalizeInput(input: DicomFileInput): DicomBufferInput | null {
  const record = input as Record<string, unknown>;
  const fileName =
    (typeof record.fileName === 'string' && record.fileName) ||
    (typeof record.name === 'string' && record.name) ||
    'dicom';
  const data =
    (record.data as ArrayBuffer | Uint8Array | undefined) ??
    (record.buffer as ArrayBuffer | Uint8Array | undefined);
  if (!data) return null;
  return { fileName, data };
}

function parseSliceFromBuffer(input: DicomBufferInput): ParsedSlice | null {
  if (isIgnoredFileName(input.fileName)) return null;
  const bytes = asBytes(input.data);
  if (!isLikelyDicomFile(bytes, input.fileName)) return null;

  let dataSet: ExtendedDataSet;
  try {
    dataSet = parseDicomDataset(bytes);
  } catch {
    return null;
  }

  let header: SliceHeaderMetadata;
  try {
    header = parseSliceHeaderFromDataset(dataSet, input.fileName);
  } catch {
    return null;
  }
  if (!header.rows || !header.columns) return null;
  if (header.pixelDataOffset < 0 && header.pixelDataLength <= 0) return null;

  const numberOfFrames = Math.max(1, Math.round(readFloat(dataSet, 'x00280008') ?? 1));
  return { fileName: input.fileName, header, dataSet, numberOfFrames };
}

/**
 * Parse, group, sort, and assemble every DICOM buffer into a StudyCollection.
 * Localizers/scouts with a different matrix/orientation are skipped.
 */
export async function assembleVolumesFromBuffers(
  inputs: DicomFileInput[],
  onProgress?: IngestProgressCallback,
): Promise<StudyCollection> {
  const started = Date.now();
  const normalized = inputs
    .map(normalizeInput)
    .filter((input): input is DicomBufferInput => input !== null);

  const parsed: ParsedSlice[] = [];
  let processed = 0;
  for (const input of normalized) {
    const slice = parseSliceFromBuffer(input);
    if (slice) parsed.push(slice);
    processed++;
    if (processed % 16 === 0 || processed === normalized.length) {
      onProgress?.({
        phase: 'Parsing DICOM headers',
        processed,
        total: normalized.length,
        fileName: input.fileName,
      });
    }
  }

  if (!parsed.length) {
    return {
      studyInstanceUID: '',
      patientName: '',
      patientId: '',
      studyDate: '',
      studyDescription: '',
      volumes: [],
    };
  }

  const groups = new Map<string, ParsedSlice[]>();
  for (const slice of parsed) {
    const key = `${slice.header.studyInstanceUID}\u0000${slice.header.seriesInstanceUID}`;
    const list = groups.get(key);
    if (list) list.push(slice);
    else groups.set(key, [slice]);
  }

  const volumes: VolumeData[] = [];
  const groupList = Array.from(groups.values());
  let built = 0;
  for (const group of groupList) {
    if (isLocalizerSeriesGroup(group)) {
      built++;
      onProgress?.({
        phase: 'Decoding pixel data',
        processed: built,
        total: groupList.length,
        fileName: group[0]?.fileName,
      });
      continue;
    }

    // Native multi-frame DICOM-SEG (BINARY 1-bit packed, FRACTIONAL, or LABELMAP).
    if (
      group.length === 1 &&
      group[0].header.modality === 'SEG' &&
      (group[0].numberOfFrames > 1 || Boolean(group[0].dataSet.elements['x52009230']?.items?.length))
    ) {
      try {
        const segVolume = await parseLocalDicomSegVolume({
          dataSet: group[0].dataSet,
          header: group[0].header,
          numberOfFrames: group[0].numberOfFrames,
          startedMs: started,
        });
        volumes.push(segVolume);
      } catch {
        // Skip corrupt SEG object rather than failing the study.
      }
      built++;
      onProgress?.({
        phase: 'Decoding pixel data',
        processed: built,
        total: groupList.length,
        fileName: group[0]?.fileName,
      });
      continue;
    }

    const headerSlices: HeaderSlice[] = group.map((slice) => ({
      header: slice.header,
      numberOfFrames: slice.numberOfFrames,
      getPixels: async (frameIndex: number) => {
        const h = slice.header;
        return decodePixelData({
          dataSet: slice.dataSet,
          transferSyntaxUID: h.transferSyntaxUID,
          rows: h.rows,
          columns: h.columns,
          bitsAllocated: h.bitsAllocated,
          bitsStored: h.bitsStored,
          highBit: h.highBit,
          samplesPerPixel: h.samplesPerPixel,
          pixelRepresentation: h.pixelRepresentation,
          photometricInterpretation: h.photometricInterpretation,
          numberOfFrames: slice.numberOfFrames,
          frameIndex,
        });
      },
    }));

    try {
      const volume = await buildVolumeFromHeaderSlices(headerSlices, { startTimeMs: started });
      volumes.push(volume);
    } catch {
      // Skip broken series rather than aborting the entire hospital CD.
    }
    built++;
    onProgress?.({
      phase: 'Decoding pixel data',
      processed: built,
      total: groupList.length,
      fileName: group[0]?.fileName,
    });
  }

  const first = parsed[0].header;
  return {
    studyInstanceUID: first.studyInstanceUID,
    patientName: first.patientName,
    patientId: first.patientId,
    studyDate: first.studyDate,
    studyDescription: first.studyDescription,
    volumes,
  };
}

/** Convenience helper for DICOMweb and tests. */
export function parseDicomTime(tm: string | undefined): number | null {
  return parseDicomTimeToSeconds(tm);
}
