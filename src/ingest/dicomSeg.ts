import { buildVolumeGeometry, vec3Cross, vec3Dot, vec3Normalize } from '../core/math';
import type { SliceHeaderMetadata, Vec3, VolumeData, VolumeGeometry } from '../core/types';
import { decodePixelData, TRANSFER_SYNTAX } from './codecs';

interface DicomElementLike {
  tag?: string;
  vr?: string;
  dataOffset?: number;
  length?: number;
  items?: Array<{ dataSet?: SegDataSetLike }>;
}

export interface SegDataSetLike {
  byteArray: Uint8Array;
  elements: Record<string, DicomElementLike | undefined>;
  string(tag: string, index?: number): string | undefined;
  uint16(tag: string, index?: number): number | undefined;
  floatString(tag: string, index?: number): number | undefined;
}

export type SegmentLabelEntry = NonNullable<VolumeData['segmentLabels']>[number];

const FALLBACK_PALETTE: Vec3[] = [
  [1.0, 0.24, 0.28], // vivid oncology coral-red (tumors / primary lesions)
  [0.22, 0.78, 0.96], // clear cyan (lungs / parenchyma)
  [0.34, 0.88, 0.56], // emerald-mint
  [0.98, 0.76, 0.22], // warm amber (spinal cord / critical OAR)
  [0.78, 0.42, 0.98], // mauve-violet
  [1.0, 0.52, 0.22], // bright orange
  [0.48, 0.68, 1.0], // cobalt
  [0.96, 0.46, 0.74], // rose
];

const LESION_RE = /(gtv|ctv|ptv|tumor|tumour|neoplasm|lesion|metasta|cancer|mass|nodule|enhancing|necrosis|edema|core)/i;

function readString(ds: SegDataSetLike | undefined, tag: string): string | undefined {
  if (!ds) return undefined;
  const v = ds.string(tag);
  return v === undefined || v.trim() === '' ? undefined : v.trim();
}

function readFloat(ds: SegDataSetLike | undefined, tag: string): number | undefined {
  if (!ds) return undefined;
  const v = ds.floatString(tag);
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

function readUint16(ds: SegDataSetLike | undefined, tag: string, index = 0): number | undefined {
  if (!ds) return undefined;
  const v = ds.uint16(tag, index);
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

function readDsNumbers(value: string | undefined): number[] {
  if (!value) return [];
  return value
    .split('\\')
    .map((p) => Number.parseFloat(p.trim()))
    .filter((n) => Number.isFinite(n));
}

function firstItem(ds: SegDataSetLike | undefined, tag: string): SegDataSetLike | undefined {
  return ds?.elements[tag]?.items?.[0]?.dataSet;
}

function sequenceItems(ds: SegDataSetLike | undefined, tag: string): SegDataSetLike[] {
  const items = ds?.elements[tag]?.items ?? [];
  const out: SegDataSetLike[] = [];
  for (const item of items) {
    if (item?.dataSet) out.push(item.dataSet);
  }
  return out;
}

/**
 * Convert DICOM PS3.3 C.10.7.1.1 16-bit unsigned CIELab [L, a, b] in [0..65535]
 * into sRGB [r, g, b] in [0..1] (D65 illuminant).
 */
export function dicomCielabToRgb(l16: number, a16: number, b16: number): Vec3 {
  const L = (l16 / 65535) * 100;
  const a = (a16 / 65535) * 255 - 128;
  const b = (b16 / 65535) * 255 - 128;

  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;

  const delta = 6 / 29;
  const invF = (t: number): number =>
    t > delta ? t * t * t : 3 * delta * delta * (t - 4 / 29);

  // D65 reference white
  const X = 0.95047 * invF(fx);
  const Y = 1.0 * invF(fy);
  const Z = 1.08883 * invF(fz);

  const rl = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z;
  const gl = -0.969266 * X + 1.8760108 * Y + 0.041556 * Z;
  const bl = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;

  const gamma = (c: number): number => {
    const clamped = Math.max(0, Math.min(1, c));
    return clamped <= 0.0031308
      ? 12.92 * clamped
      : 1.055 * Math.pow(clamped, 1 / 2.4) - 0.055;
  };

  return [gamma(rl), gamma(gl), gamma(bl)];
}

function colorKey(rgb: Vec3): string {
  return `${Math.round(rgb[0] * 20)},${Math.round(rgb[1] * 20)},${Math.round(rgb[2] * 20)}`;
}

function buildSegmentName(label?: string, description?: string, id = 1): string {
  const cleanLabel = label?.trim() ?? '';
  const cleanDesc = description?.trim() ?? '';
  if (cleanDesc && cleanLabel) {
    if (cleanDesc.toLowerCase() === cleanLabel.toLowerCase()) return cleanLabel;
    if (cleanDesc.toLowerCase().includes(cleanLabel.toLowerCase())) return cleanDesc;
    if (cleanLabel.toLowerCase().includes(cleanDesc.toLowerCase())) return cleanLabel;
    return `${cleanDesc} (${cleanLabel})`;
  }
  return cleanDesc || cleanLabel || `Segment ${id}`;
}

/**
 * Extract segment metadata from DICOM SegmentSequence (0062,0002), ensuring
 * lesions get distinct high-contrast colors and duplicate DICOM CIELab colors
 * are disambiguated for immediate visual clarity.
 */
export function extractDicomSegmentLabels(ds: SegDataSetLike): SegmentLabelEntry[] {
  const items = sequenceItems(ds, 'x00620002');
  if (!items.length) return [];

  const usedKeys = new Set<string>();
  const labels: SegmentLabelEntry[] = [];

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const id = readUint16(item, 'x00620004') ?? i + 1;
    if (id <= 0 || id > 255) continue;

    const segLabel = readString(item, 'x00620005');
    const segDesc = readString(item, 'x00620006');
    const name = buildSegmentName(segLabel, segDesc, id);
    const isLesion = LESION_RE.test(name);

    const l16 = readUint16(item, 'x0062000d', 0);
    const a16 = readUint16(item, 'x0062000d', 1);
    const b16 = readUint16(item, 'x0062000d', 2);

    let color: Vec3;
    if (isLesion) {
      color = FALLBACK_PALETTE[0];
    } else if (l16 !== undefined && a16 !== undefined && b16 !== undefined) {
      const candidate = dicomCielabToRgb(l16, a16, b16);
      const key = colorKey(candidate);
      color = usedKeys.has(key) ? FALLBACK_PALETTE[(i + 1) % FALLBACK_PALETTE.length] : candidate;
    } else {
      color = FALLBACK_PALETTE[(i + 1) % FALLBACK_PALETTE.length];
    }

    usedKeys.add(colorKey(color));
    labels.push({
      id,
      name,
      color,
      opacity: isLesion ? 0.85 : 0.42,
      visible: true,
    });
  }

  return labels;
}

function isUncompressedTransferSyntax(ts: string): boolean {
  return (
    ts === TRANSFER_SYNTAX.implicitLittleEndian ||
    ts === TRANSFER_SYNTAX.explicitLittleEndian ||
    ts === TRANSFER_SYNTAX.explicitBigEndian ||
    ts === ''
  );
}

/**
 * Unpack a single DICOM-SEG frame (BINARY 1-bit packed, FRACTIONAL 8-bit, or LABELMAP 8/16-bit)
 * into a 3D Uint8Array label volume at `sliceOffset`, respecting priority so smaller / tumor
 * labels are never overwritten by enclosing organ masks (e.g., GTV-1 inside Lung-Left).
 */
export function writeSegFrameToVolume(args: {
  target: Uint8Array;
  sliceOffset: number;
  pixelCount: number;
  frameIndex: number;
  segmentId: number;
  bitsAllocated: number;
  segmentationType: string;
  /** Either the full uncompressed PixelData buffer (packed across all frames) or single-frame bytes. */
  pixelBytes: Uint8Array;
  isFullPackedBuffer: boolean;
  /** Higher priority wins when multiple segments overlap the same voxel. */
  priorityBySegment: Map<number, number>;
}): void {
  const {
    target,
    sliceOffset,
    pixelCount,
    frameIndex,
    segmentId,
    bitsAllocated,
    segmentationType,
    pixelBytes,
    isFullPackedBuffer,
    priorityBySegment,
  } = args;

  const myPriority = priorityBySegment.get(segmentId) ?? 1;
  const segType = segmentationType.toUpperCase();

  if (bitsAllocated === 1) {
    const startBit = isFullPackedBuffer ? frameIndex * pixelCount : 0;
    const totalBits = pixelBytes.length * 8;
    const limit = Math.min(pixelCount, Math.max(0, totalBits - startBit));
    for (let p = 0; p < limit; p++) {
      const bitIndex = startBit + p;
      const bit = (pixelBytes[bitIndex >> 3] >> (bitIndex & 7)) & 1;
      if (bit !== 0) {
        const dst = sliceOffset + p;
        const existing = target[dst];
        if (existing === 0 || myPriority >= (priorityBySegment.get(existing) ?? 0)) {
          target[dst] = segmentId;
        }
      }
    }
    return;
  }

  const bytesPerPixel = Math.max(1, Math.ceil(bitsAllocated / 8));
  const frameByteOffset = isFullPackedBuffer ? frameIndex * pixelCount * bytesPerPixel : 0;
  const maxPixels = Math.min(
    pixelCount,
    Math.floor(Math.max(0, pixelBytes.length - frameByteOffset) / bytesPerPixel),
  );
  const threshold = segType === 'FRACTIONAL' ? 128 : 1;

  for (let p = 0; p < maxPixels; p++) {
    const off = frameByteOffset + p * bytesPerPixel;
    const val =
      bytesPerPixel === 1
        ? pixelBytes[off]
        : pixelBytes[off] | (pixelBytes[off + 1] << 8);
    if (segType === 'LABELMAP') {
      if (val > 0 && val <= 255) {
        target[sliceOffset + p] = val;
      }
    } else if (val >= threshold) {
      const dst = sliceOffset + p;
      const existing = target[dst];
      if (existing === 0 || myPriority >= (priorityBySegment.get(existing) ?? 0)) {
        target[dst] = segmentId;
      }
    }
  }
}

/**
 * Parse a local multi-frame DICOM-SEG dataset (BINARY, FRACTIONAL, or LABELMAP)
 * into a spatially aligned 3D VolumeData with per-segment metadata & colors.
 */
export async function parseLocalDicomSegVolume(args: {
  dataSet: SegDataSetLike;
  header: SliceHeaderMetadata;
  numberOfFrames: number;
  startedMs?: number;
}): Promise<VolumeData> {
  const { dataSet, header, numberOfFrames, startedMs = Date.now() } = args;
  const nx = header.columns;
  const ny = header.rows;
  const pixelCount = nx * ny;
  const segType = readString(dataSet, 'x00620001') ?? 'BINARY';

  const shared = firstItem(dataSet, 'x52009229');
  const sharedMeasures = firstItem(shared, 'x00289110');
  const sharedOrient = firstItem(shared, 'x00209116');

  const sharedPs = readDsNumbers(readString(sharedMeasures, 'x00280030'));
  const pixelSpacing: [number, number] = [
    sharedPs[0] ?? header.pixelSpacing[0] ?? 1,
    sharedPs[1] ?? header.pixelSpacing[1] ?? 1,
  ];
  const sharedIop = readDsNumbers(readString(sharedOrient, 'x00200037'));
  const iop: [number, number, number, number, number, number] =
    sharedIop.length >= 6
      ? [sharedIop[0], sharedIop[1], sharedIop[2], sharedIop[3], sharedIop[4], sharedIop[5]]
      : header.imageOrientationPatient;

  const sharedSliceThick =
    readFloat(sharedMeasures, 'x00180088') ??
    readFloat(sharedMeasures, 'x00180050') ??
    (header.sliceThickness > 0 ? header.sliceThickness : 1);

  const rowDir = vec3Normalize([iop[0], iop[1], iop[2]]);
  const colDir = vec3Normalize([iop[3], iop[4], iop[5]]);
  const normal = vec3Normalize(vec3Cross(rowDir, colDir));

  const perFrameItems = sequenceItems(dataSet, 'x52009230');
  const frameCount = Math.max(1, numberOfFrames, perFrameItems.length);

  interface FrameMeta {
    frameIndex: number;
    ipp: Vec3;
    proj: number;
    segmentId: number;
  }

  const frames: FrameMeta[] = [];
  for (let f = 0; f < frameCount; f++) {
    const fg = perFrameItems[f];
    const planePos = firstItem(fg, 'x00209113');
    const ippNums = readDsNumbers(readString(planePos, 'x00200032'));
    const ipp: Vec3 =
      ippNums.length >= 3
        ? [ippNums[0], ippNums[1], ippNums[2]]
        : [
            header.imagePositionPatient[0] + normal[0] * sharedSliceThick * f,
            header.imagePositionPatient[1] + normal[1] * sharedSliceThick * f,
            header.imagePositionPatient[2] + normal[2] * sharedSliceThick * f,
          ];
    const segIdent = firstItem(fg, 'x0062000a');
    const segmentId = Math.max(1, Math.min(255, readUint16(segIdent, 'x0062000b') ?? 1));
    frames.push({
      frameIndex: f,
      ipp,
      proj: vec3Dot(ipp, normal),
      segmentId,
    });
  }

  // Determine sorted unique physical slice positions along slice normal.
  const sortedByProj = frames.slice().sort((a, b) => a.proj - b.proj);
  const uniqueProjs: number[] = [];
  const uniqueIpps: Vec3[] = [];
  for (const fr of sortedByProj) {
    if (
      uniqueProjs.length === 0 ||
      Math.abs(fr.proj - uniqueProjs[uniqueProjs.length - 1]) > 0.05
    ) {
      uniqueProjs.push(fr.proj);
      uniqueIpps.push(fr.ipp);
    }
  }

  // Compute robust Z spacing (prefer positive step between adjacent slices, else shared thickness).
  const positiveDiffs: number[] = [];
  for (let i = 1; i < uniqueProjs.length; i++) {
    const d = uniqueProjs[i] - uniqueProjs[i - 1];
    if (Number.isFinite(d) && d > 0.05) positiveDiffs.push(d);
  }
  let spacingZ = sharedSliceThick > 0 ? sharedSliceThick : 1;
  if (positiveDiffs.length > 0) {
    positiveDiffs.sort((a, b) => a - b);
    // Use minimum positive delta when sparse slices may have gaps, guarded against jitter.
    const medianDiff = positiveDiffs[positiveDiffs.length >> 1];
    const minDiff = positiveDiffs[0];
    spacingZ =
      sharedSliceThick > 0 && Math.abs(minDiff - sharedSliceThick) < 0.15
        ? sharedSliceThick
        : minDiff > 0.1 && medianDiff / minDiff < 4.5
          ? minDiff
          : medianDiff;
  }

  const minProj = uniqueProjs[0] ?? 0;
  const maxProj = uniqueProjs[uniqueProjs.length - 1] ?? 0;
  const originMm: Vec3 = uniqueIpps[0] ?? header.imagePositionPatient;

  // Build regular Z grid spanning [minProj, maxProj] so sparse SEG frames land at exact world Z.
  const spanCount =
    spacingZ > 1e-4 ? Math.round((maxProj - minProj) / spacingZ) + 1 : uniqueProjs.length;
  const useRegularGrid = spanCount >= uniqueProjs.length && spanCount <= 2048;
  const nz = Math.max(1, useRegularGrid ? spanCount : uniqueProjs.length);

  const segmentLabels = extractDicomSegmentLabels(dataSet);
  // Assign overlap priority: tumors/lesions highest priority (10), other segments ordered
  // inversely by frame count / ID so smaller targets stay visible inside larger organs.
  const frameCountBySeg = new Map<number, number>();
  for (const fr of frames) {
    frameCountBySeg.set(fr.segmentId, (frameCountBySeg.get(fr.segmentId) ?? 0) + 1);
  }
  const labelById = new Map(segmentLabels.map((l) => [l.id, l]));
  const priorityBySegment = new Map<number, number>();
  for (const [segId, count] of frameCountBySeg) {
    const name = labelById.get(segId)?.name ?? '';
    if (LESION_RE.test(name)) {
      priorityBySegment.set(segId, 1000 - segId);
    } else {
      priorityBySegment.set(segId, Math.max(1, 500 - count));
    }
  }

  const scalars = new Uint8Array(nx * ny * nz);
  const pixelEl = dataSet.elements['x7fe00010'];
  const uncompressed = isUncompressedTransferSyntax(header.transferSyntaxUID);
  const fullPixelBytes =
    uncompressed && pixelEl && pixelEl.dataOffset !== undefined && pixelEl.length !== undefined && pixelEl.length > 0
      ? dataSet.byteArray.subarray(
          pixelEl.dataOffset,
          Math.min(dataSet.byteArray.length, pixelEl.dataOffset + pixelEl.length),
        )
      : null;

  for (const fr of frames) {
    let zIndex = 0;
    if (useRegularGrid && spacingZ > 1e-4) {
      zIndex = Math.max(0, Math.min(nz - 1, Math.round((fr.proj - minProj) / spacingZ)));
    } else {
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < uniqueProjs.length; i++) {
        const dist = Math.abs(uniqueProjs[i] - fr.proj);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      }
      zIndex = bestIdx;
    }

    let frameBytes: Uint8Array;
    let isFull = false;
    if (fullPixelBytes) {
      frameBytes = fullPixelBytes;
      isFull = true;
    } else {
      frameBytes = await decodePixelData({
        dataSet,
        transferSyntaxUID: header.transferSyntaxUID,
        rows: ny,
        columns: nx,
        bitsAllocated: header.bitsAllocated,
        bitsStored: header.bitsStored,
        highBit: header.highBit,
        samplesPerPixel: header.samplesPerPixel,
        pixelRepresentation: header.pixelRepresentation,
        photometricInterpretation: header.photometricInterpretation,
        numberOfFrames: frameCount,
        frameIndex: fr.frameIndex,
      });
    }

    writeSegFrameToVolume({
      target: scalars,
      sliceOffset: zIndex * pixelCount,
      pixelCount,
      frameIndex: fr.frameIndex,
      segmentId: fr.segmentId,
      bitsAllocated: header.bitsAllocated,
      segmentationType: segType,
      pixelBytes: frameBytes,
      isFullPackedBuffer: isFull,
      priorityBySegment,
    });
  }

  let scalarMax = 0;
  for (let i = 0; i < scalars.length; i++) {
    if (scalars[i] > scalarMax) scalarMax = scalars[i];
  }

  const geometry = buildVolumeGeometry(
    [nx, ny, nz],
    [pixelSpacing[1] || 1, pixelSpacing[0] || 1, spacingZ],
    originMm,
    rowDir,
    colDir,
    normal,
  ) as VolumeGeometry;

  // Ensure every discovered segment ID has a label entry.
  const finalLabels = segmentLabels.length
    ? segmentLabels
    : Array.from(frameCountBySeg.keys())
        .sort((a, b) => a - b)
        .map((id, idx) => ({
          id,
          name: `Segment ${id}`,
          color: FALLBACK_PALETTE[idx % FALLBACK_PALETTE.length],
          opacity: 0.55,
          visible: true,
        }));

  return {
    id: `${header.seriesInstanceUID || 'seg'}:${header.sopInstanceUID || header.fileName}`,
    label: header.seriesDescription || 'DICOM-SEG',
    modality: 'SEG',
    studyInstanceUID: header.studyInstanceUID,
    seriesInstanceUID: header.seriesInstanceUID,
    studyDate: header.studyDate,
    patientName: header.patientName,
    patientId: header.patientId,
    geometry,
    scalars,
    scalarMin: 0,
    scalarMax,
    defaultWindowCenter: Math.max(1, scalarMax * 0.5),
    defaultWindowWidth: Math.max(2, scalarMax),
    segmentLabels: finalLabels,
    sliceCount: nz,
    loadTimeMs: Math.max(0, Date.now() - startedMs),
    transferSyntaxSummary: header.transferSyntaxUID,
  };
}
