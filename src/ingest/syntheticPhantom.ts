import { buildVolumeGeometry } from '../core/math';
import type {
  PetSliceMetadata,
  SliceHeaderMetadata,
  StudyCollection,
  Vec3,
  VolumeData,
  VolumeGeometry,
} from '../core/types';
import { computePetSuvFactor } from './petSuv';

/* -------------------------------------------------------------------------- */
/* Phantom constants                                                          */
/* -------------------------------------------------------------------------- */

const CT_NX = 192;
const CT_NY = 192;
const CT_NZ = 160;
const CT_SPACING = 1.5;
const CT_ORIGIN = -144;
const CT_Z_ORIGIN = -120;

const PET_NX = 96;
const PET_NY = 96;
const PET_NZ = 80;
const PET_SPACING = 3;
const PET_ORIGIN = -144;
const PET_Z_ORIGIN = -120;

const STUDY_UID = '1.2.826.0.1.3680043.8.498.999.20260101.1';
const CT_SERIES_UID = '1.2.826.0.1.3680043.8.498.999.20260101.2';
const PET_SERIES_UID = '1.2.826.0.1.3680043.8.498.999.20260101.3';
const SEG_SERIES_UID = '1.2.826.0.1.3680043.8.498.999.20260101.4';
const FOR_UID = '1.2.826.0.1.3680043.8.498.999.20260101.5';
const PATIENT_NAME = 'THORACIC^PHANTOM';
const PATIENT_ID = 'PHANTOM-ONC-001';
const STUDY_DATE = '20260101';

interface Finding {
  name: string;
  center: Vec3;
  radiusMm: number;
  peakSuv: number;
  segment: number;
  color: Vec3;
}

const FINDINGS: Finding[] = [
  {
    name: 'RUL primary tumor',
    center: [-58, -5, 48],
    radiusMm: 13,
    peakSuv: 11.8,
    segment: 1,
    color: [1.0, 0.22, 0.18],
  },
  {
    name: 'Subcarinal lymph node',
    center: [4, 20, 8],
    radiusMm: 8,
    peakSuv: 6.4,
    segment: 2,
    color: [1.0, 0.78, 0.12],
  },
  {
    name: 'LLL satellite nodule',
    center: [58, 8, -52],
    radiusMm: 7,
    peakSuv: 3.2,
    segment: 3,
    color: [0.12, 0.82, 1.0],
  },
  {
    name: 'Right hilar node',
    center: [-24, 16, -14],
    radiusMm: 6,
    peakSuv: 4.7,
    segment: 4,
    color: [0.82, 0.36, 1.0],
  },
];

function makeGeometry(
  dimensions: Vec3,
  spacing: Vec3,
  origin: Vec3,
): VolumeGeometry {
  return buildVolumeGeometry(
    dimensions,
    spacing,
    origin,
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  );
}

function makeHeader(
  modality: SliceHeaderMetadata['modality'],
  seriesUID: string,
  sopUID: string,
  seriesDescription: string,
  seriesNumber: number,
  rows: number,
  columns: number,
  spacingX: number,
  spacingY: number,
  spacingZ: number,
  origin: Vec3,
  windowCenter: number,
  windowWidth: number,
  pet?: PetSliceMetadata,
): SliceHeaderMetadata {
  return {
    id: `${seriesUID}:${sopUID}`,
    fileName: `synthetic-${sopUID}`,
    studyInstanceUID: STUDY_UID,
    seriesInstanceUID: seriesUID,
    sopInstanceUID: sopUID,
    frameOfReferenceUID: FOR_UID,
    modality,
    patientName: PATIENT_NAME,
    patientId: PATIENT_ID,
    studyDate: STUDY_DATE,
    studyDescription: 'Synthetic Thoracic Oncology Phantom',
    seriesDescription,
    seriesNumber,
    instanceNumber: 1,
    rows,
    columns,
    bitsAllocated: modality === 'SEG' ? 8 : 16,
    bitsStored: modality === 'SEG' ? 8 : 16,
    highBit: modality === 'SEG' ? 7 : 15,
    pixelRepresentation: modality === 'PT' ? 1 : 0,
    samplesPerPixel: 1,
    photometricInterpretation: 'MONOCHROME2',
    transferSyntaxUID: '1.2.840.10008.1.2.1',
    pixelSpacing: [spacingY, spacingX],
    sliceThickness: spacingZ,
    imagePositionPatient: origin,
    imageOrientationPatient: [1, 0, 0, 0, 1, 0],
    rescaleSlope: 1,
    rescaleIntercept: 0,
    windowCenter,
    windowWidth,
    pixelDataOffset: -1,
    pixelDataLength: -1,
    pet,
  };
}

/* -------------------------------------------------------------------------- */
/* CT + SEG generation                                                        */
/* -------------------------------------------------------------------------- */

function generateCtAndSeg(): {
  ct: Float32Array;
  seg: Uint8Array;
  ctMin: number;
  ctMax: number;
  ctGeometry: VolumeGeometry;
  segGeometry: VolumeGeometry;
} {
  const ct = new Float32Array(CT_NX * CT_NY * CT_NZ);
  const seg = new Uint8Array(CT_NX * CT_NY * CT_NZ);
  const xs = new Float32Array(CT_NX);
  const ys = new Float32Array(CT_NY);
  for (let x = 0; x < CT_NX; x++) xs[x] = CT_ORIGIN + x * CT_SPACING;
  for (let y = 0; y < CT_NY; y++) ys[y] = CT_ORIGIN + y * CT_SPACING;

  let ctMin = Infinity;
  let ctMax = -Infinity;
  const slicePlane = CT_NX * CT_NY;

  for (let z = 0; z < CT_NZ; z++) {
    const zmm = CT_Z_ORIGIN + z * CT_SPACING;
    const lungZ = zmm / 92;
    const lungZ2 = lungZ * lungZ;
    const liverZ = zmm >= -98 && zmm <= -42;
    const heartZ = zmm >= -52 && zmm <= 38;

    // Branching pulmonary vessel centrelines move gently with z.
    const vesselPhase = z * 0.075;
    const v0x = -52 + 9 * Math.sin(vesselPhase);
    const v0y = -8 + 7 * Math.cos(vesselPhase * 1.15);
    const v1x = -34 + 6 * Math.cos(vesselPhase * 0.9);
    const v1y = 14 + 5 * Math.sin(vesselPhase * 1.3);
    const v2x = 54 + 8 * Math.cos(vesselPhase * 1.05);
    const v2y = -2 + 7 * Math.sin(vesselPhase * 0.8);
    const v3x = 38 + 5 * Math.sin(vesselPhase * 1.25);
    const v3y = 24 + 6 * Math.cos(vesselPhase * 0.95);

    for (let y = 0; y < CT_NY; y++) {
      const ymm = ys[y];
      const bodyY = ymm / 85;
      const bodyY2 = bodyY * bodyY;
      const rowBase = z * slicePlane + y * CT_NX;

      for (let x = 0; x < CT_NX; x++) {
        const xmm = xs[x];
        const idx = rowBase + x;
        const bodyX = xmm / 110;
        const bodyQ = bodyX * bodyX + bodyY2;

        if (bodyQ > 1) {
          ct[idx] = -1000;
          if (ctMin > -1000) ctMin = -1000;
          continue;
        }

        let hu = 42;

        // Subcutaneous fat ring.
        if (bodyQ > 0.815) hu = -82;

        // Rib cage: a thin elliptical bone shell just inside the fat.
        if (bodyQ > 0.645 && bodyQ < 0.715) hu = 880;

        // Lungs (two ellipsoids with z tapering).
        const rdx = (xmm + 50) / 37;
        const rdy = (ymm + 10) / 55;
        const rightLung = rdx * rdx + rdy * rdy + lungZ2 < 1;
        const ldx = (xmm - 52) / 40;
        const ldy = (ymm + 5) / 58;
        const leftLung = ldx * ldx + ldy * ldy + lungZ2 < 1;

        if (rightLung || leftLung) {
          hu = -855;
          // Pulmonary vasculature.
          let dx = xmm - v0x;
          let dy = ymm - v0y;
          let d2 = dx * dx + dy * dy;
          if (d2 < 9) hu = 95 - d2 * 7;
          else if (d2 < 30) hu = -120;

          dx = xmm - v1x;
          dy = ymm - v1y;
          d2 = dx * dx + dy * dy;
          if (d2 < 5) hu = 70;
          else if (d2 < 18) hu = -220;

          dx = xmm - v2x;
          dy = ymm - v2y;
          d2 = dx * dx + dy * dy;
          if (d2 < 10) hu = 90 - d2 * 6;
          else if (d2 < 32) hu = -150;

          dx = xmm - v3x;
          dy = ymm - v3y;
          d2 = dx * dx + dy * dy;
          if (d2 < 4) hu = 65;
          else if (d2 < 16) hu = -250;
        }

        // Mediastinum / heart / great vessels.
        if (heartZ) {
          const hx = (xmm - 10) / 31;
          const hy = (ymm - 4) / 27;
          const heartQ = hx * hx + hy * hy;
          if (heartQ < 1) {
            hu = heartQ > 0.55 ? 62 : 38;
          }
        }

        const aortaX = xmm / 11;
        const aortaY = (ymm - 28) / 11;
        if (aortaX * aortaX + aortaY * aortaY < 1) hu = 44;

        // Spine and sternum.
        const spineX = xmm / 17;
        const spineY = (ymm - 66) / 17;
        if (spineX * spineX + spineY * spineY < 1) hu = 850;

        const sternumX = xmm / 10;
        const sternumY = (ymm + 78) / 8;
        if (sternumX * sternumX + sternumY * sternumY < 1) hu = 820;

        // Liver (lower right abdomen).
        if (liverZ) {
          const lx = (xmm + 56) / 46;
          const ly = (ymm - 24) / 35;
          if (lx * lx + ly * ly < 1) hu = 58;
        }

        // Deterministic low-amplitude texture keeps the phantom from looking
        // unnaturally flat without compromising HU statistics.
        hu += ((x * 17 + y * 31 + z * 47) & 7) - 3;

        ct[idx] = hu;
        if (hu < ctMin) ctMin = hu;
        if (hu > ctMax) ctMax = hu;
      }
    }
  }

  // Stamp the oncology findings into CT+SEG in tight bounding boxes. This
  // keeps the main 7M-voxel anatomy loop free of per-voxel lesion tests.
  for (const finding of FINDINGS) {
    const [cx, cy, cz] = finding.center;
    const radius = finding.radiusMm;
    const radius2 = radius * radius;
    const ix0 = Math.max(0, Math.floor((cx - radius - CT_ORIGIN) / CT_SPACING));
    const ix1 = Math.min(CT_NX - 1, Math.ceil((cx + radius - CT_ORIGIN) / CT_SPACING));
    const iy0 = Math.max(0, Math.floor((cy - radius - CT_ORIGIN) / CT_SPACING));
    const iy1 = Math.min(CT_NY - 1, Math.ceil((cy + radius - CT_ORIGIN) / CT_SPACING));
    const iz0 = Math.max(0, Math.floor((cz - radius - CT_Z_ORIGIN) / CT_SPACING));
    const iz1 = Math.min(CT_NZ - 1, Math.ceil((cz + radius - CT_Z_ORIGIN) / CT_SPACING));

    for (let iz = iz0; iz <= iz1; iz++) {
      const dz = CT_Z_ORIGIN + iz * CT_SPACING - cz;
      const dz2 = dz * dz;
      if (dz2 > radius2) continue;
      for (let iy = iy0; iy <= iy1; iy++) {
        const dy = CT_ORIGIN + iy * CT_SPACING - cy;
        const dxy2 = dz2 + dy * dy;
        if (dxy2 > radius2) continue;
        const rowBase = (iz * CT_NY + iy) * CT_NX;
        for (let ix = ix0; ix <= ix1; ix++) {
          const dx = CT_ORIGIN + ix * CT_SPACING - cx;
          if (dxy2 + dx * dx <= radius2) {
            ct[rowBase + ix] = 68;
            seg[rowBase + ix] = finding.segment;
          }
        }
      }
    }
  }

  // Guarantee that each finding has a labelled centre voxel visible in MPR.
  for (const finding of FINDINGS) {
    const ix = Math.max(0, Math.min(CT_NX - 1, Math.round((finding.center[0] - CT_ORIGIN) / CT_SPACING)));
    const iy = Math.max(0, Math.min(CT_NY - 1, Math.round((finding.center[1] - CT_ORIGIN) / CT_SPACING)));
    const iz = Math.max(0, Math.min(CT_NZ - 1, Math.round((finding.center[2] - CT_Z_ORIGIN) / CT_SPACING)));
    seg[(iz * CT_NY + iy) * CT_NX + ix] = finding.segment;
  }

  return {
    ct,
    seg,
    ctMin: Number.isFinite(ctMin) ? ctMin : -1000,
    ctMax: Number.isFinite(ctMax) ? ctMax : 900,
    ctGeometry: makeGeometry(
      [CT_NX, CT_NY, CT_NZ],
      [CT_SPACING, CT_SPACING, CT_SPACING],
      [CT_ORIGIN, CT_ORIGIN, CT_Z_ORIGIN],
    ),
    segGeometry: makeGeometry(
      [CT_NX, CT_NY, CT_NZ],
      [CT_SPACING, CT_SPACING, CT_SPACING],
      [CT_ORIGIN, CT_ORIGIN, CT_Z_ORIGIN],
    ),
  };
}

/* -------------------------------------------------------------------------- */
/* PET SUVbw generation                                                       */
/* -------------------------------------------------------------------------- */

function generatePet(): {
  pet: Float32Array;
  petMin: number;
  petMax: number;
  geometry: VolumeGeometry;
} {
  const pet = new Float32Array(PET_NX * PET_NY * PET_NZ);
  const xs = new Float32Array(PET_NX);
  const ys = new Float32Array(PET_NY);
  for (let x = 0; x < PET_NX; x++) xs[x] = PET_ORIGIN + x * PET_SPACING;
  for (let y = 0; y < PET_NY; y++) ys[y] = PET_ORIGIN + y * PET_SPACING;

  let petMin = Infinity;
  let petMax = -Infinity;
  const slicePlane = PET_NX * PET_NY;

  for (let z = 0; z < PET_NZ; z++) {
    const zmm = PET_Z_ORIGIN + z * PET_SPACING;
    const lungZ = zmm / 92;
    const lungZ2 = lungZ * lungZ;
    const liverZ = zmm >= -98 && zmm <= -42;
    const heartZ = zmm >= -52 && zmm <= 38;

    for (let y = 0; y < PET_NY; y++) {
      const ymm = ys[y];
      const bodyY = ymm / 85;
      const bodyY2 = bodyY * bodyY;
      const rowBase = z * slicePlane + y * PET_NX;

      for (let x = 0; x < PET_NX; x++) {
        const xmm = xs[x];
        const idx = rowBase + x;
        const bodyX = xmm / 110;
        const bodyQ = bodyX * bodyX + bodyY2;

        let suv = 0;
        if (bodyQ <= 1) {
          suv = 0.52;
          if (bodyQ > 0.815) suv = 0.22; // fat

          const rdx = (xmm + 50) / 37;
          const rdy = (ymm + 10) / 55;
          const rightLung = rdx * rdx + rdy * rdy + lungZ2 < 1;
          const ldx = (xmm - 52) / 40;
          const ldy = (ymm + 5) / 58;
          const leftLung = ldx * ldx + ldy * ldy + lungZ2 < 1;
          if (rightLung || leftLung) suv = 0.38;

          if (heartZ) {
            const hx = (xmm - 10) / 31;
            const hy = (ymm - 4) / 27;
            const heartQ = hx * hx + hy * hy;
            if (heartQ < 1) suv = heartQ > 0.55 ? 2.4 : 1.6;
          }

          const aortaX = xmm / 11;
          const aortaY = (ymm - 28) / 11;
          if (aortaX * aortaX + aortaY * aortaY < 1) suv = 1.8;

          if (liverZ) {
            const lx = (xmm + 56) / 46;
            const ly = (ymm - 24) / 35;
            if (lx * lx + ly * ly < 1) suv = 2.4;
          }

          // Four oncology findings, modelled as Gaussian activity peaks.
          for (let f = 0; f < FINDINGS.length; f++) {
            const finding = FINDINGS[f];
            const dx = xmm - finding.center[0];
            const dy = ymm - finding.center[1];
            const dz = zmm - finding.center[2];
            const sigma = finding.radiusMm * 0.62;
            const cutoff = sigma * 3;
            if (Math.abs(dx) > cutoff || Math.abs(dy) > cutoff || Math.abs(dz) > cutoff) {
              continue;
            }
            const g = Math.exp(-0.5 * (dx * dx + dy * dy + dz * dz) / (sigma * sigma));
            const target = 0.38 + (finding.peakSuv - 0.38) * g;
            if (target > suv) suv = target;
          }
        }

        pet[idx] = suv;
        if (suv < petMin) petMin = suv;
        if (suv > petMax) petMax = suv;
      }
    }
  }

  // Snap the nearest voxel to each centre to the exact SUVmax so the phantom
  // reports the intended QIBA-style values even on a coarse 3 mm grid.
  for (const finding of FINDINGS) {
    const ix = Math.max(0, Math.min(PET_NX - 1, Math.round((finding.center[0] - PET_ORIGIN) / PET_SPACING)));
    const iy = Math.max(0, Math.min(PET_NY - 1, Math.round((finding.center[1] - PET_ORIGIN) / PET_SPACING)));
    const iz = Math.max(0, Math.min(PET_NZ - 1, Math.round((finding.center[2] - PET_Z_ORIGIN) / PET_SPACING)));
    const idx = (iz * PET_NY + iy) * PET_NX + ix;
    if (pet[idx] < finding.peakSuv) pet[idx] = finding.peakSuv;
    if (pet[idx] > petMax) petMax = pet[idx];
  }

  return {
    pet,
    petMin: Number.isFinite(petMin) ? petMin : 0,
    petMax: Number.isFinite(petMax) ? petMax : 11.8,
    geometry: makeGeometry(
      [PET_NX, PET_NY, PET_NZ],
      [PET_SPACING, PET_SPACING, PET_SPACING],
      [PET_ORIGIN, PET_ORIGIN, PET_Z_ORIGIN],
    ),
  };
}

/* -------------------------------------------------------------------------- */
/* Public factory                                                             */
/* -------------------------------------------------------------------------- */

/**
 * Generate a deterministic thoracic oncology phantom:
 *  - 192×192×160 CT at 1.5 mm isotropic (torso, fat, ribs, spine, lungs,
 *    branching vessels, mediastinum, heart, aorta, liver)
 *  - 96×96×80 PET SUVbw at 3 mm isotropic (myocardium/liver ≈ 2.4)
 *  - 192×192×160 SEG with labels 1/2/3/4 for four oncology findings
 *
 * The CT and SEG are generated in a single pass and the entire study is built
 * synchronously, typically in well under 250 ms on a modern laptop.
 */
export function generateThoracicOncologyPhantom(): StudyCollection {
  const started = Date.now();

  const { ct, seg, ctMin, ctMax, ctGeometry, segGeometry } = generateCtAndSeg();
  const { pet, petMin, petMax, geometry: petGeometry } = generatePet();

  const petMeta: PetSliceMetadata = {
    units: 'GML',
    suvType: 'BW',
    patientWeightKg: 70,
    patientHeightM: 1.75,
    patientSex: 'M',
    seriesTime: '120000',
    acquisitionTime: '130000',
    radiopharmaceuticalStartTime: '120000',
    radionuclideTotalDoseBq: 370e6,
    radionuclideHalfLifeSec: 6586.2,
    decayCorrection: 'START',
  };
  const petResult = computePetSuvFactor(petMeta, 1, 0);

  const elapsed = Math.max(0, Date.now() - started);

  const ctHeader = makeHeader(
    'CT',
    CT_SERIES_UID,
    'SYNTH-CT-1',
    'Thoracic Oncology Phantom CT',
    1,
    CT_NY,
    CT_NX,
    CT_SPACING,
    CT_SPACING,
    CT_SPACING,
    [CT_ORIGIN, CT_ORIGIN, CT_Z_ORIGIN],
    40,
    400,
  );
  const petHeader = makeHeader(
    'PT',
    PET_SERIES_UID,
    'SYNTH-PET-1',
    'FDG PET SUVbw',
    2,
    PET_NY,
    PET_NX,
    PET_SPACING,
    PET_SPACING,
    PET_SPACING,
    [PET_ORIGIN, PET_ORIGIN, PET_Z_ORIGIN],
    5,
    10,
    petMeta,
  );
  const segHeader = makeHeader(
    'SEG',
    SEG_SERIES_UID,
    'SYNTH-SEG-1',
    'AI Oncology Segmentation',
    3,
    CT_NY,
    CT_NX,
    CT_SPACING,
    CT_SPACING,
    CT_SPACING,
    [CT_ORIGIN, CT_ORIGIN, CT_Z_ORIGIN],
    1.5,
    3,
  );

  const ctVolume: VolumeData = {
    id: 'phantom-ct',
    label: 'Thoracic Phantom CT',
    modality: 'CT',
    studyInstanceUID: STUDY_UID,
    seriesInstanceUID: CT_SERIES_UID,
    studyDate: STUDY_DATE,
    patientName: PATIENT_NAME,
    patientId: PATIENT_ID,
    geometry: ctGeometry,
    scalars: ct,
    scalarMin: ctMin,
    scalarMax: ctMax,
    defaultWindowCenter: 40,
    defaultWindowWidth: 400,
    sliceCount: CT_NZ,
    loadTimeMs: elapsed,
    transferSyntaxSummary: 'Synthetic uncompressed CT',
  };

  const petVolume: VolumeData = {
    id: 'phantom-pet',
    label: 'FDG PET SUVbw',
    modality: 'PT',
    studyInstanceUID: STUDY_UID,
    seriesInstanceUID: PET_SERIES_UID,
    studyDate: STUDY_DATE,
    patientName: PATIENT_NAME,
    patientId: PATIENT_ID,
    geometry: petGeometry,
    scalars: pet,
    scalarMin: petMin,
    scalarMax: petMax,
    defaultWindowCenter: 5,
    defaultWindowWidth: 10,
    petCalibration: {
      units: 'GML',
      patientWeightKg: 70,
      injectedDoseMBq: 370,
      decayMinutes: 60,
      halfLifeSec: 6586.2,
      suvFactor: petResult.suvFactor,
      warning: petResult.warning,
    },
    sliceCount: PET_NZ,
    loadTimeMs: elapsed,
    transferSyntaxSummary: 'Synthetic uncompressed PET',
  };

  const segVolume: VolumeData = {
    id: 'phantom-seg',
    label: 'AI Oncology Segmentation',
    modality: 'SEG',
    studyInstanceUID: STUDY_UID,
    seriesInstanceUID: SEG_SERIES_UID,
    studyDate: STUDY_DATE,
    patientName: PATIENT_NAME,
    patientId: PATIENT_ID,
    geometry: segGeometry,
    scalars: seg,
    scalarMin: 0,
    scalarMax: Math.max(...FINDINGS.map((finding) => finding.segment)),
    defaultWindowCenter: 1.5,
    defaultWindowWidth: 3,
    segmentLabels: FINDINGS.map((finding) => ({
      id: finding.segment,
      name: finding.name,
      color: finding.color,
      opacity: 0.55,
      visible: true,
    })),
    sliceCount: CT_NZ,
    loadTimeMs: elapsed,
    transferSyntaxSummary: 'Synthetic uncompressed SEG',
  };

  // Keep headers referenced so the synthetic study stays self-describing for
  // downstream code that inspects the original slice metadata.
  void ctHeader;
  void petHeader;
  void segHeader;

  return {
    studyInstanceUID: STUDY_UID,
    patientName: PATIENT_NAME,
    patientId: PATIENT_ID,
    studyDate: STUDY_DATE,
    studyDescription: 'Synthetic Thoracic Oncology Phantom',
    volumes: [ctVolume, petVolume, segVolume],
  };
}
