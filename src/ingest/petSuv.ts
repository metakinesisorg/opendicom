import type { PetSliceMetadata, VolumeData } from '../core/types';

/**
 * QIBA-compliant PET SUV calibration.
 *
 * The returned `suvFactor` is the multiplier that is applied *after* the
 * vendor rescale transform:
 *
 *   SUV = (storedPixel * RescaleSlope + RescaleIntercept) * suvFactor
 *
 * Keeping the factor separate from the rescale transform is important because
 * GE frequently varies RescaleSlope per slice while Philips stores direct SUV
 * scale factors in private tags.
 */
export interface PetSuvResult {
  suvFactor: number;
  suvType: 'SUVbw' | 'SUVlbm' | 'SUV';
  decayFactor: number;
  elapsedSec: number;
  halfLifeSec: number;
  patientWeightKg: number;
  leanBodyMassKg: number;
  injectedDoseBq: number;
  injectedDoseMBq: number;
  warning?: string;
}

export const F18_HALF_LIFE_SEC = 6586.2;
export const DEFAULT_PATIENT_WEIGHT_KG = 70;

function warn(...messages: string[]): string | undefined {
  const clean = messages.filter(Boolean);
  return clean.length ? clean.join('; ') : undefined;
}

/** Parse a DICOM TM value (`HH`, `HHMM`, `HHMMSS.ffffff`) into seconds. */
export function parseDicomTimeToSeconds(tm?: string): number | null {
  if (!tm) return null;
  const clean = String(tm).trim().replace(/:/g, '');
  if (!clean) return null;
  const match = /^(\d{1,2})(\d{2})?(\d{2})?(?:\.(\d+))?$/.exec(clean);
  if (!match) return null;

  const hours = Number(match[1]);
  const minutes = match[2] !== undefined ? Number(match[2]) : 0;
  const seconds = match[3] !== undefined ? Number(match[3]) : 0;
  if (hours > 23 || minutes > 59 || seconds > 60) return null;

  const fraction = match[4] ? Number(`0.${match[4]}`) : 0;
  return hours * 3600 + minutes * 60 + seconds + fraction;
}

/**
 * Janmahasatian lean body mass (LBM / LBW) in kg.
 * Male:   9270 * W / (6680 + 216 * BMI)
 * Female: 9270 * W / (8780 + 244 * BMI)
 */
export function computeJanmahasatianLbmKg(
  weightKg: number,
  heightM: number,
  sex?: string,
): number {
  const w = Number.isFinite(weightKg) && weightKg > 0 ? weightKg : DEFAULT_PATIENT_WEIGHT_KG;
  const h = Number.isFinite(heightM) && heightM > 0 ? heightM : 1.7;
  const bmi = w / (h * h);
  const female = (sex ?? '').trim().toUpperCase().startsWith('F');
  const lbm = female
    ? (9270 * w) / (8780 + 244 * bmi)
    : (9270 * w) / (6680 + 216 * bmi);
  return Number.isFinite(lbm) && lbm > 0 ? lbm : w * 0.72;
}

function safeFloat(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function nonZero(value: number | undefined): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value !== 0 ? value : undefined;
}

/**
 * Compute the PET SUV multiplier for a single slice.
 *
 * Handles:
 *  - BQML activity concentration with decay correction to the acquisition time
 *  - Philips CNTS private tags (7053,1000) and (7053,1009)
 *  - GML images which already carry SUV units
 *  - Missing/zero patient weight (fallback 70 kg + suvWarning)
 *  - Missing half-life (F-18 default)
 *  - Negative decay intervals (clamped to zero + suvWarning, never throws)
 *
 * @param pet PET slice metadata from the DICOM header
 * @param rescaleSlope RescaleSlope (0028,1053), default 1
 * @param rescaleIntercept RescaleIntercept (0028,1052), default 0
 */
export function computePetSuvFactor(
  pet: PetSliceMetadata,
  rescaleSlope = 1,
  rescaleIntercept = 0,
): PetSuvResult {
  const warnings: string[] = [];

  const units = String(pet.units ?? '').trim().toUpperCase();
  const slope = Number.isFinite(rescaleSlope) && rescaleSlope !== 0 ? rescaleSlope : 1;
  const intercept = Number.isFinite(rescaleIntercept) ? rescaleIntercept : 0;

  let weightKg = safeFloat(pet.patientWeightKg, NaN);
  if (!Number.isFinite(weightKg) || weightKg <= 0) {
    weightKg = DEFAULT_PATIENT_WEIGHT_KG;
    warnings.push(
      `PatientWeight (0010,1030) missing or zero; using ${DEFAULT_PATIENT_WEIGHT_KG} kg fallback for SUV calculation`,
    );
  }

  let heightM = safeFloat(pet.patientHeightM, NaN);
  if (!Number.isFinite(heightM) || heightM <= 0) {
    heightM = 1.7;
    warnings.push('PatientSize (0010,1020) missing; using 1.7 m fallback for lean body mass');
  } else if (heightM > 3) {
    // Some vendors store PatientSize in cm.
    heightM /= 100;
  }

  const leanBodyMassKg = computeJanmahasatianLbmKg(weightKg, heightM, pet.patientSex);
  const suvType: PetSuvResult['suvType'] =
    (pet.suvType ?? '').trim().toUpperCase() === 'LBM' ? 'SUVlbm' : 'SUVbw';
  const massGrams = (suvType === 'SUVlbm' ? leanBodyMassKg : weightKg) * 1000;

  let halfLifeSec = safeFloat(pet.radionuclideHalfLifeSec, NaN);
  if (!Number.isFinite(halfLifeSec) || halfLifeSec <= 0) {
    halfLifeSec = F18_HALF_LIFE_SEC;
    warnings.push('RadionuclideHalfLife missing; using F-18 half-life 6586.2 s');
  }

  const doseBq = nonZero(pet.radionuclideTotalDoseBq);
  if (!doseBq) {
    warnings.push('RadionuclideTotalDose missing or zero; SUV calibration may be unavailable');
  }

  const scanTime = parseDicomTimeToSeconds(pet.acquisitionTime ?? pet.seriesTime);
  const startTime = parseDicomTimeToSeconds(pet.radiopharmaceuticalStartTime);
  let elapsedSec = 0;
  let decayFactor = 1;

  const decayCorrection = String(pet.decayCorrection ?? '').trim().toUpperCase();
  const decayDisabled = decayCorrection === 'NONE';

  if (scanTime !== null && startTime !== null) {
    elapsedSec = scanTime - startTime;
    if (elapsedSec < 0) {
      warnings.push(
        `Negative decay interval (${elapsedSec.toFixed(1)} s) between injection and acquisition; clamped to 0 s`,
      );
      elapsedSec = 0;
    }
    if (!decayDisabled) {
      decayFactor = Math.pow(2, -elapsedSec / halfLifeSec);
    }
  } else {
    warnings.push(
      'Injection or acquisition time missing; decay correction disabled (decay factor = 1)',
    );
  }
  if (!Number.isFinite(decayFactor) || decayFactor <= 0) {
    decayFactor = 1;
    warnings.push('Invalid decay factor; using 1');
  }

  let suvFactor = 1;
  let warning: string | undefined;

  if (units === 'GML') {
    // Stored values are already SUV. Only undo an unexpected rescale slope.
    suvFactor = 1 / slope;
  } else if (units === 'CNTS' || units === 'PROPCNTS') {
    const philipsSuvScale = nonZero(pet.philipsSuvScaleFactor);
    const philipsActivityScale = nonZero(pet.philipsActivityScaleFactor);

    if (philipsSuvScale !== undefined) {
      // Philips direct SUV scale factor is per stored count. Compensate for a
      // non-unit RescaleSlope so the assembled volume is in SUVbw/LBM.
      suvFactor = philipsSuvScale / slope;
    } else if (philipsActivityScale !== undefined) {
      const activityPerStoredCount = philipsActivityScale / slope;
      if (doseBq) {
        suvFactor = (activityPerStoredCount * massGrams) / (doseBq * decayFactor);
      } else {
        suvFactor = activityPerStoredCount;
      }
    } else if (doseBq) {
      warnings.push('CNTS PET image without Philips scale factors; assuming counts are Bq/mL');
      suvFactor = massGrams / (doseBq * decayFactor);
    } else {
      suvFactor = 1;
    }
  } else if (units === 'BQML' || units === '' || units === 'BQML\0') {
    if (doseBq) {
      suvFactor = massGrams / (doseBq * decayFactor);
    } else {
      suvFactor = 1;
    }
  } else {
    warnings.push(`Unsupported PET Units (${units || 'missing'}); using unity SUV factor`);
    suvFactor = 1;
  }

  if (intercept !== 0) {
    warnings.push('Non-zero RescaleIntercept present on PET slice');
  }
  if (!Number.isFinite(suvFactor) || suvFactor <= 0) {
    suvFactor = 1;
    warnings.push('Invalid SUV factor; using unity factor');
  }

  warning = warn(...warnings);
  pet.decayFactor = decayFactor;
  pet.computedSuvFactor = suvFactor;
  if (warning) pet.suvWarning = warning;
  else delete pet.suvWarning;

  return {
    suvFactor,
    suvType,
    decayFactor,
    elapsedSec,
    halfLifeSec,
    patientWeightKg: weightKg,
    leanBodyMassKg,
    injectedDoseBq: doseBq ?? 0,
    injectedDoseMBq: (doseBq ?? 0) / 1e6,
    warning,
  };
}

export interface PetSuvOverrides {
  patientWeightKg?: number;
  injectedDoseMBq?: number;
  injectedDoseBq?: number;
  uptakeTimeSec?: number;
  uptakeTimeMinutes?: number;
  suvType?: string;
}

/**
 * Recompute an already-calibrated PET volume in-place when the user edits
 * patient weight, injected dose, or uptake time in the UI.
 *
 * The volume is multiplied by `newFactor / oldFactor`, preserving all original
 * stored pixel information and the per-slice rescale slopes used at ingestion.
 */
export function recomputePetVolumeSuv(
  volume: VolumeData,
  overrides: PetSuvOverrides | number = {},
  injectedDoseMBq?: number,
  uptakeTimeMinutes?: number,
): VolumeData {
  const opts: PetSuvOverrides =
    typeof overrides === 'number'
      ? {
          patientWeightKg: overrides,
          injectedDoseMBq,
          uptakeTimeMinutes,
        }
      : overrides;

  const cal = volume.petCalibration;
  if (!cal) return volume;

  const oldFactor = Number.isFinite(cal.suvFactor) && cal.suvFactor > 0 ? cal.suvFactor : 1;
  const units = String(cal.units ?? '').trim().toUpperCase();

  // GML and direct-scale CNTS volumes are already SUV; changing weight/dose does
  // not alter a vendor-reconstructed SUV image.
  if (units === 'GML') return volume;

  const weightKg =
    Number.isFinite(opts.patientWeightKg) && (opts.patientWeightKg as number) > 0
      ? (opts.patientWeightKg as number)
      : cal.patientWeightKg > 0
        ? cal.patientWeightKg
        : DEFAULT_PATIENT_WEIGHT_KG;

  const doseBq =
    Number.isFinite(opts.injectedDoseBq) && (opts.injectedDoseBq as number) > 0
      ? (opts.injectedDoseBq as number)
      : Number.isFinite(opts.injectedDoseMBq) && (opts.injectedDoseMBq as number) > 0
        ? (opts.injectedDoseMBq as number) * 1e6
        : cal.injectedDoseMBq > 0
          ? cal.injectedDoseMBq * 1e6
          : 0;

  const elapsedSec =
    Number.isFinite(opts.uptakeTimeSec) && (opts.uptakeTimeSec as number) >= 0
      ? (opts.uptakeTimeSec as number)
      : Number.isFinite(opts.uptakeTimeMinutes) && (opts.uptakeTimeMinutes as number) >= 0
        ? (opts.uptakeTimeMinutes as number) * 60
        : Math.max(0, cal.decayMinutes * 60);

  const halfLifeSec =
    Number.isFinite(cal.halfLifeSec) && cal.halfLifeSec > 0
      ? cal.halfLifeSec
      : F18_HALF_LIFE_SEC;
  const decayFactor = Math.pow(2, -elapsedSec / halfLifeSec);
  const massGrams = weightKg * 1000;

  let newFactor = oldFactor;
  if (doseBq > 0) {
    newFactor = massGrams / (doseBq * decayFactor);
  }

  if (!Number.isFinite(newFactor) || newFactor <= 0) return volume;
  const ratio = newFactor / oldFactor;

  if (ratio !== 1) {
    if (volume.scalars instanceof Float32Array) {
      const s = volume.scalars;
      for (let i = 0; i < s.length; i++) s[i] *= ratio;
    } else {
      const converted = new Float32Array(volume.scalars.length);
      for (let i = 0; i < volume.scalars.length; i++) {
        converted[i] = (volume.scalars[i] as number) * ratio;
      }
      volume.scalars = converted;
    }
  }

  let min = Infinity;
  let max = -Infinity;
  const scalars = volume.scalars;
  for (let i = 0; i < scalars.length; i++) {
    const v = scalars[i] as number;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  volume.scalarMin = Number.isFinite(min) ? min : 0;
  volume.scalarMax = Number.isFinite(max) ? max : 0;

  volume.petCalibration = {
    ...cal,
    patientWeightKg: weightKg,
    injectedDoseMBq: doseBq / 1e6,
    decayMinutes: elapsedSec / 60,
    halfLifeSec,
    suvFactor: newFactor,
  };
  return volume;
}
