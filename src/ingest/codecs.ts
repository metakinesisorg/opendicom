/**
 * Lazy DICOM pixel codec layer.
 *
 * Every WASM/JS decoder is imported on first use so application startup stays
 * instant and Vite only pulls the codec chunk that a study actually needs.
 */
import dicomParser from 'dicom-parser';

import openjphWasmUrl from '@cornerstonejs/codec-openjph/wasm?url';
import charlsWasmUrl from '@cornerstonejs/codec-charls/wasm?url';
import openjpegWasmUrl from '@cornerstonejs/codec-openjpeg/wasm?url';
import libjpegTurboWasmUrl from '@cornerstonejs/codec-libjpeg-turbo-8bit/wasm?url';

export const TRANSFER_SYNTAX = {
  implicitLittleEndian: '1.2.840.10008.1.2',
  explicitLittleEndian: '1.2.840.10008.1.2.1',
  explicitBigEndian: '1.2.840.10008.1.2.2',
  deflatedExplicitLittleEndian: '1.2.840.10008.1.2.1.99',
  rleLossless: '1.2.840.10008.1.2.5',
  jpegBaseline: '1.2.840.10008.1.2.4.50',
  jpegExtended: '1.2.840.10008.1.2.4.51',
  jpegLossless14: '1.2.840.10008.1.2.4.57',
  jpegLossless14Sv1: '1.2.840.10008.1.2.4.70',
  jpegLsLossless: '1.2.840.10008.1.2.4.80',
  jpegLsNearLossless: '1.2.840.10008.1.2.4.81',
  jpeg2000Lossless: '1.2.840.10008.1.2.4.90',
  jpeg2000: '1.2.840.10008.1.2.4.91',
  htj2kLosslessRpcl: '1.2.840.10008.1.2.4.201',
  htj2kLossless: '1.2.840.10008.1.2.4.202',
  htj2k: '1.2.840.10008.1.2.4.203',
} as const;

export interface PixelDecodeRequest {
  transferSyntaxUID: string;
  rows: number;
  columns: number;
  bitsAllocated: number;
  bitsStored: number;
  highBit?: number;
  samplesPerPixel: number;
  pixelRepresentation: 0 | 1;
  photometricInterpretation?: string;
}

export interface DicomDataSetLike {
  byteArray: Uint8Array;
  elements: Record<string, unknown>;
}

export interface DicomPixelSource extends PixelDecodeRequest {
  dataSet: DicomDataSetLike;
  numberOfFrames?: number;
  frameIndex?: number;
}

export interface FrameDecodeRequest extends PixelDecodeRequest {
  bytes: Uint8Array;
}

const UNCOMPRESSED = new Set<string>([
  TRANSFER_SYNTAX.implicitLittleEndian,
  TRANSFER_SYNTAX.explicitLittleEndian,
  TRANSFER_SYNTAX.explicitBigEndian,
]);

const RLE = new Set<string>([TRANSFER_SYNTAX.rleLossless]);
const HTJ2K = new Set<string>([
  TRANSFER_SYNTAX.htj2kLosslessRpcl,
  TRANSFER_SYNTAX.htj2kLossless,
  TRANSFER_SYNTAX.htj2k,
]);
const JPEG_LS = new Set<string>([
  TRANSFER_SYNTAX.jpegLsLossless,
  TRANSFER_SYNTAX.jpegLsNearLossless,
]);
const JPEG_2000 = new Set<string>([
  TRANSFER_SYNTAX.jpeg2000Lossless,
  TRANSFER_SYNTAX.jpeg2000,
]);
const JPEG_LOSSLESS = new Set<string>([
  TRANSFER_SYNTAX.jpegLossless14,
  TRANSFER_SYNTAX.jpegLossless14Sv1,
]);
const JPEG_BASELINE = new Set<string>([
  TRANSFER_SYNTAX.jpegBaseline,
  TRANSFER_SYNTAX.jpegExtended,
]);

export function isEncapsulatedTransferSyntax(transferSyntaxUID: string): boolean {
  return (
    RLE.has(transferSyntaxUID) ||
    HTJ2K.has(transferSyntaxUID) ||
    JPEG_LS.has(transferSyntaxUID) ||
    JPEG_2000.has(transferSyntaxUID) ||
    JPEG_LOSSLESS.has(transferSyntaxUID) ||
    JPEG_BASELINE.has(transferSyntaxUID)
  );
}

export function isCompressedTransferSyntax(transferSyntaxUID: string): boolean {
  return isEncapsulatedTransferSyntax(transferSyntaxUID);
}

/* -------------------------------------------------------------------------- */
/* WASM factory loading                                                       */
/* -------------------------------------------------------------------------- */

let openjphPromise: Promise<any> | null = null;
let charlsPromise: Promise<any> | null = null;
let openjpegPromise: Promise<any> | null = null;
let libjpegTurboPromise: Promise<any> | null = null;
let jpegLosslessPromise: Promise<any> | null = null;

async function instantiateWasmFactory(factory: any, wasmUrl: string): Promise<any> {
  if (typeof factory !== 'function') return factory;

  let wasmBinary: ArrayBuffer | undefined;
  if (typeof fetch === 'function') {
    try {
      const response = await fetch(wasmUrl);
      if (response.ok) wasmBinary = await response.arrayBuffer();
    } catch {
      // Fall through to Emscripten's locateFile loader.
    }
  }
  const config: Record<string, unknown> = { locateFile: () => wasmUrl };
  if (wasmBinary) config.wasmBinary = wasmBinary;
  return factory(config);
}

async function getOpenJPH(): Promise<any> {
  if (!openjphPromise) {
    openjphPromise = (async () => {
      // @ts-expect-error - package has no bundled TypeScript declarations
      const imported: any = await import('@cornerstonejs/codec-openjph');
      return instantiateWasmFactory(imported.default ?? imported, openjphWasmUrl);
    })();
  }
  return openjphPromise;
}

async function getCharLS(): Promise<any> {
  if (!charlsPromise) {
    charlsPromise = (async () => {
      // @ts-expect-error - package has no bundled TypeScript declarations
      const imported: any = await import('@cornerstonejs/codec-charls');
      return instantiateWasmFactory(imported.default ?? imported, charlsWasmUrl);
    })();
  }
  return charlsPromise;
}

async function getOpenJPEG(): Promise<any> {
  if (!openjpegPromise) {
    openjpegPromise = (async () => {
      // @ts-expect-error - package has no bundled TypeScript declarations
      const imported: any = await import('@cornerstonejs/codec-openjpeg');
      return instantiateWasmFactory(imported.default ?? imported, openjpegWasmUrl);
    })();
  }
  return openjpegPromise;
}

async function getLibjpegTurbo(): Promise<any> {
  if (!libjpegTurboPromise) {
    libjpegTurboPromise = (async () => {
      // @ts-expect-error - package has no bundled TypeScript declarations
      const imported: any = await import('@cornerstonejs/codec-libjpeg-turbo-8bit');
      return instantiateWasmFactory(imported.default ?? imported, libjpegTurboWasmUrl);
    })();
  }
  return libjpegTurboPromise;
}

async function getJpegLossless(): Promise<any> {
  if (!jpegLosslessPromise) {
    jpegLosslessPromise = (async () => {
      const imported: any = await import('@cornerstonejs/jpeg-lossless-decoder-js');
      return imported.default ?? imported;
    })();
  }
  return jpegLosslessPromise;
}

/* -------------------------------------------------------------------------- */
/* Byte helpers                                                               */
/* -------------------------------------------------------------------------- */

function copyDecodedBuffer(value: any): Uint8Array {
  if (!value) return new Uint8Array(0);
  if (value instanceof Uint8Array) return new Uint8Array(value);
  if (value instanceof ArrayBuffer) return new Uint8Array(value.slice(0));
  if (ArrayBuffer.isView(value)) {
    return new Uint8Array(value.buffer, value.byteOffset, value.byteLength).slice();
  }
  return new Uint8Array(0);
}

function expectedDecodedBytes(
  request: PixelDecodeRequest,
  frameInfo?: { width?: number; height?: number; componentCount?: number; bitsPerSample?: number },
): number {
  const width = frameInfo?.width && frameInfo.width > 0 ? frameInfo.width : request.columns;
  const height = frameInfo?.height && frameInfo.height > 0 ? frameInfo.height : request.rows;
  const components =
    frameInfo?.componentCount && frameInfo.componentCount > 0
      ? frameInfo.componentCount
      : Math.max(1, request.samplesPerPixel || 1);
  const bits =
    frameInfo?.bitsPerSample && frameInfo.bitsPerSample > 0
      ? frameInfo.bitsPerSample
      : request.bitsAllocated || 8;
  const bytesPerSample = Math.max(1, Math.ceil(bits / 8));
  return Math.max(0, width * height * components * bytesPerSample);
}

function normalizeDecoded(value: any, expectedLength: number): Uint8Array {
  let out = copyDecodedBuffer(value);
  if (expectedLength > 0 && out.length !== expectedLength) {
    if (out.length > expectedLength) {
      out = out.subarray(0, expectedLength);
    } else {
      const padded = new Uint8Array(expectedLength);
      padded.set(out);
      out = padded;
    }
  }
  return out;
}

function swapBytes(src: Uint8Array, bytesPerSample: number): Uint8Array {
  if (bytesPerSample <= 1) return new Uint8Array(src);
  const out = new Uint8Array(src);
  if (bytesPerSample === 2) {
    for (let i = 0; i + 1 < out.length; i += 2) {
      const b = out[i];
      out[i] = out[i + 1];
      out[i + 1] = b;
    }
  } else if (bytesPerSample === 4) {
    for (let i = 0; i + 3 < out.length; i += 4) {
      const b0 = out[i];
      const b1 = out[i + 1];
      out[i] = out[i + 3];
      out[i + 1] = out[i + 2];
      out[i + 2] = b1;
      out[i + 3] = b0;
    }
  }
  return out;
}

/* -------------------------------------------------------------------------- */
/* DICOM Annex G RLE decoder                                                  */
/* -------------------------------------------------------------------------- */

/**
 * Exact DICOM PS3.5 Annex G RLE Lossless decoder.
 *
 * RLE segments are ordered sample-major, byte-plane-minor, most significant
 * byte first. The output is always little-endian interleaved sample bytes so it
 * can be consumed by DataView / typed-array readers directly.
 */
export function decodeRleLossless(
  src: Uint8Array,
  rows: number,
  columns: number,
  samplesPerPixel = 1,
  bitsAllocated = 16,
): Uint8Array {
  if (src.length < 8) throw new Error('RLE: truncated segment header');
  const view = new DataView(src.buffer, src.byteOffset, src.byteLength);
  const numSegments = Math.min(view.getUint32(0, true), 64);
  if (numSegments === 0) throw new Error('RLE: no segments');

  const pixelCount = Math.max(0, rows * columns);
  const bytesPerSample = Math.max(1, Math.ceil(bitsAllocated / 8));
  const samples = Math.max(1, samplesPerPixel);
  const frameSize = pixelCount * samples * bytesPerSample;
  const out = new Uint8Array(frameSize);

  for (let segmentIndex = 0; segmentIndex < numSegments; segmentIndex++) {
    const offset = view.getUint32(4 + segmentIndex * 4, true);
    if (offset === 0 || offset >= src.length) continue;

    const sample = Math.floor(segmentIndex / bytesPerSample);
    if (sample >= samples) continue;
    const msbPlaneIndex = segmentIndex % bytesPerSample;
    const bytePlane = bytesPerSample - 1 - msbPlaneIndex;

    let p = offset;
    let q = 0;
    while (q < pixelCount && p < src.length) {
      const control = src[p++];
      if (control < 128) {
        const count = control + 1;
        const end = Math.min(pixelCount, q + count);
        while (q < end && p < src.length) {
          out[(q * samples + sample) * bytesPerSample + bytePlane] = src[p++];
          q++;
        }
      } else {
        const count = 257 - control;
        if (p >= src.length) break;
        const value = src[p++];
        const end = Math.min(pixelCount, q + count);
        while (q < end) {
          out[(q * samples + sample) * bytesPerSample + bytePlane] = value;
          q++;
        }
      }
    }
  }
  return out;
}

/* -------------------------------------------------------------------------- */
/* Encapsulated frame extraction                                              */
/* -------------------------------------------------------------------------- */

interface DicomElementLike {
  tag?: string;
  dataOffset?: number;
  length?: number;
  basicOffsetTable?: number[];
  fragments?: Array<{ offset: number; position: number; length: number }>;
  encapsulatedPixelData?: boolean;
}

export function extractEncapsulatedFrame(
  dataSet: DicomDataSetLike,
  frameIndex = 0,
  numberOfFrames = 1,
): Uint8Array {
  const element = (dataSet.elements as Record<string, DicomElementLike | undefined>)['x7fe00010'];
  if (!element) throw new Error('No PixelData (7FE0,0010) element');

  const parser: any = dicomParser;
  const basicOffsetTable = element.basicOffsetTable ?? [];
  const fragments = element.fragments ?? [];

  if (basicOffsetTable.length > 0 && frameIndex < basicOffsetTable.length) {
    const bytes = parser.readEncapsulatedImageFrame(dataSet, element, frameIndex, basicOffsetTable, fragments);
    return new Uint8Array(bytes);
  }

  if (fragments.length === 0) throw new Error('Encapsulated PixelData has no fragments');

  if (numberOfFrames > 1 && frameIndex < fragments.length) {
    const bytes = parser.readEncapsulatedPixelDataFromFragments(
      dataSet,
      element,
      frameIndex,
      1,
      fragments,
    );
    return new Uint8Array(bytes);
  }

  const bytes = parser.readEncapsulatedPixelDataFromFragments(
    dataSet,
    element,
    0,
    fragments.length,
    fragments,
  );
  return new Uint8Array(bytes);
}

export function extractNativePixelData(dataSet: DicomDataSetLike, request: PixelDecodeRequest): Uint8Array {
  const element = (dataSet.elements as Record<string, DicomElementLike | undefined>)['x7fe00010'];
  if (!element || element.dataOffset === undefined) throw new Error('No native PixelData element');

  const bytesPerSample = Math.max(1, Math.ceil((request.bitsAllocated || 8) / 8));
  const expected = request.rows * request.columns * Math.max(1, request.samplesPerPixel) * bytesPerSample;
  const length = element.length && element.length > 0 ? element.length : expected;
  const start = element.dataOffset;
  const end = Math.min(dataSet.byteArray.length, start + length);
  return dataSet.byteArray.slice(start, Math.max(start, end));
}

/* -------------------------------------------------------------------------- */
/* WASM / JS decoding                                                         */
/* -------------------------------------------------------------------------- */

async function decodeWithWasmFactory(
  modulePromise: Promise<any>,
  decoderClassName: string,
  src: Uint8Array,
  request: PixelDecodeRequest,
  callReadHeader: boolean,
): Promise<Uint8Array> {
  const module = await modulePromise;
  const DecoderCtor = module?.[decoderClassName];
  if (typeof DecoderCtor !== 'function') {
    throw new Error(`Decoder ${decoderClassName} not exported by codec module`);
  }

  const decoder = new DecoderCtor();
  try {
    const encoded = decoder.getEncodedBuffer(src.length);
    encoded.set(src);
    if (callReadHeader && typeof decoder.readHeader === 'function') decoder.readHeader();
    decoder.decode();
    const info = typeof decoder.getFrameInfo === 'function' ? decoder.getFrameInfo() : undefined;
    const expected = expectedDecodedBytes(request, info);
    return normalizeDecoded(decoder.getDecodedBuffer(), expected);
  } finally {
    try {
      decoder.delete?.();
    } catch {
      // Ignore double-delete / finalizer races.
    }
  }
}

async function decodeJpegLossless(src: Uint8Array, request: PixelDecodeRequest): Promise<Uint8Array> {
  const module = await getJpegLossless();
  const DecoderCtor = module?.Decoder ?? module?.default?.Decoder;
  if (typeof DecoderCtor !== 'function') throw new Error('JPEG Lossless Decoder not exported');

  const decoder = new DecoderCtor();
  const copy = new Uint8Array(src);
  const decoded = decoder.decode(copy.buffer, 0, copy.byteLength);
  return normalizeDecoded(decoded, expectedDecodedBytes(request));
}

/**
 * Decode a single frame from an already-extracted byte payload.
 * Useful for DICOMweb frame endpoints where no DataSet is available.
 */
export async function decodeFrameBytes(request: FrameDecodeRequest): Promise<Uint8Array> {
  const { bytes, transferSyntaxUID } = request;

  if (UNCOMPRESSED.has(transferSyntaxUID)) {
    const bytesPerSample = Math.max(1, Math.ceil((request.bitsAllocated || 8) / 8));
    if (transferSyntaxUID === TRANSFER_SYNTAX.explicitBigEndian) {
      return swapBytes(bytes, bytesPerSample);
    }
    return new Uint8Array(bytes);
  }

  if (RLE.has(transferSyntaxUID)) {
    return decodeRleLossless(
      bytes,
      request.rows,
      request.columns,
      request.samplesPerPixel,
      request.bitsAllocated,
    );
  }

  if (HTJ2K.has(transferSyntaxUID)) {
    return decodeWithWasmFactory(getOpenJPH(), 'HTJ2KDecoder', bytes, request, true);
  }

  if (JPEG_LS.has(transferSyntaxUID)) {
    return decodeWithWasmFactory(getCharLS(), 'JpegLSDecoder', bytes, request, false);
  }

  if (JPEG_2000.has(transferSyntaxUID)) {
    return decodeWithWasmFactory(getOpenJPEG(), 'J2KDecoder', bytes, request, true);
  }

  if (JPEG_LOSSLESS.has(transferSyntaxUID)) {
    return decodeJpegLossless(bytes, request);
  }

  if (JPEG_BASELINE.has(transferSyntaxUID)) {
    return decodeWithWasmFactory(getLibjpegTurbo(), 'JPEGDecoder', bytes, request, true);
  }

  throw new Error(`Unsupported transfer syntax ${transferSyntaxUID || '(empty)'}`);
}

/**
 * Extract + decode the requested frame from a parsed DICOM DataSet.
 * Native (uncompressed) pixel data and all encapsulated syntaxes are supported.
 */
export async function decodePixelData(source: DicomPixelSource): Promise<Uint8Array> {
  const transferSyntaxUID = source.transferSyntaxUID || TRANSFER_SYNTAX.implicitLittleEndian;
  const frameIndex = Math.max(0, source.frameIndex ?? 0);
  const numberOfFrames = Math.max(1, source.numberOfFrames ?? 1);
  const request: PixelDecodeRequest = {
    transferSyntaxUID,
    rows: source.rows,
    columns: source.columns,
    bitsAllocated: source.bitsAllocated,
    bitsStored: source.bitsStored,
    highBit: source.highBit,
    samplesPerPixel: source.samplesPerPixel,
    pixelRepresentation: source.pixelRepresentation,
    photometricInterpretation: source.photometricInterpretation,
  };

  if (UNCOMPRESSED.has(transferSyntaxUID)) {
    const bytes = extractNativePixelData(source.dataSet, request);
    if (numberOfFrames <= 1) {
      return decodeFrameBytes({ ...request, bytes });
    }

    // Native multi-frame objects store frames contiguously; slice out the
    // requested frame before applying endian conversion / bit unpacking.
    const bitsPerFrame =
      request.rows * request.columns * Math.max(1, request.samplesPerPixel) * Math.max(1, request.bitsAllocated);
    const frameBytes = Math.ceil(bitsPerFrame / 8);
    if (frameBytes <= 0) return decodeFrameBytes({ ...request, bytes });

    const start = frameIndex * frameBytes;
    let frame = bytes.subarray(start, Math.min(bytes.length, start + frameBytes));
    if (frame.length < frameBytes) {
      const padded = new Uint8Array(frameBytes);
      padded.set(frame);
      frame = padded;
    }
    return decodeFrameBytes({ ...request, bytes: frame });
  }

  const bytes = extractEncapsulatedFrame(source.dataSet, frameIndex, numberOfFrames);
  return decodeFrameBytes({ ...request, bytes });
}
