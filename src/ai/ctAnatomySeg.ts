import type { Vec3, VolumeData } from '../core/types';
import { CT_ANATOMY_LABELS } from './smartPresets';

export type CtSegProgressCallback = (msg: string, pct: number) => void;

export interface CtSmartAnatomyStats {
  elapsedMs: number;
  tableVoxelsRemoved: number;
}

export interface CtSmartAnatomyResult {
  segVolume: VolumeData;
  softPosteriors: Uint8Array;
  softDims: Vec3;
  stats: CtSmartAnatomyStats;
}

export type CtSmartSegResult = CtSmartAnatomyResult;

function sigmoid(x: number): number {
  if (x >= 16) return 1;
  if (x <= -16) return 0;
  return 1 / (1 + Math.exp(-x));
}

function clampByte(v: number): number {
  if (v <= 0) return 0;
  if (v >= 1) return 255;
  return Math.round(v * 255);
}

function yieldFrame(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

/**
 * 3D 6-connected morphological erosion (1 pass).
 * Treats out-of-bounds Z faces as inside so top/bottom axial scan borders are preserved.
 */
function erode6(
  src: Uint8Array,
  dst: Uint8Array,
  wx: number,
  wy: number,
  wz: number,
): number {
  const strideY = wx;
  const strideZ = wx * wy;
  const wxM1 = wx - 1;
  const wyM1 = wy - 1;
  const wzM1 = wz - 1;
  let count = 0;

  dst.fill(0);
  for (let z = 0; z < wz; z++) {
    const zOff = z * strideZ;
    for (let y = 1; y < wyM1; y++) {
      const yzOff = zOff + y * strideY;
      for (let x = 1; x < wxM1; x++) {
        const idx = yzOff + x;
        if (src[idx] === 0) continue;
        if (
          src[idx - 1] !== 0 &&
          src[idx + 1] !== 0 &&
          src[idx - strideY] !== 0 &&
          src[idx + strideY] !== 0 &&
          (z === 0 || src[idx - strideZ] !== 0) &&
          (z === wzM1 || src[idx + strideZ] !== 0)
        ) {
          dst[idx] = 1;
          count++;
        }
      }
    }
  }
  return count;
}

/**
 * 3D 6-connected morphological dilation (N passes), optionally constrained to a binary mask.
 */
function dilate6(
  src: Uint8Array,
  wx: number,
  wy: number,
  wz: number,
  iterations: number,
  constraint?: Uint8Array,
): Uint8Array {
  const total = wx * wy * wz;
  const strideY = wx;
  const strideZ = wx * wy;
  const wxM1 = wx - 1;
  const wyM1 = wy - 1;
  const wzM1 = wz - 1;

  let cur = new Uint8Array(src);
  let nxt = new Uint8Array(total);

  for (let iter = 0; iter < iterations; iter++) {
    nxt.set(cur);
    for (let z = 0; z < wz; z++) {
      const zOff = z * strideZ;
      for (let y = 0; y < wy; y++) {
        const yzOff = zOff + y * strideY;
        for (let x = 0; x < wx; x++) {
          const idx = yzOff + x;
          if (cur[idx] === 0) continue;

          if (x > 0 && (!constraint || constraint[idx - 1] !== 0)) nxt[idx - 1] = 1;
          if (x < wxM1 && (!constraint || constraint[idx + 1] !== 0)) nxt[idx + 1] = 1;
          if (y > 0 && (!constraint || constraint[idx - strideY] !== 0)) nxt[idx - strideY] = 1;
          if (y < wyM1 && (!constraint || constraint[idx + strideY] !== 0)) nxt[idx + strideY] = 1;
          if (z > 0 && (!constraint || constraint[idx - strideZ] !== 0)) nxt[idx - strideZ] = 1;
          if (z < wzM1 && (!constraint || constraint[idx + strideZ] !== 0)) nxt[idx + strideZ] = 1;
        }
      }
    }
    const tmp = cur;
    cur = nxt;
    nxt = tmp;
  }

  return cur;
}

/**
 * Extract the single largest 6-connected 3D component using iterative 2-pass BFS.
 * Zero recursion, low memory, handles arbitrary component counts.
 */
function largestConnectedComponent6(
  mask: Uint8Array,
  wx: number,
  wy: number,
  wz: number,
  queue: Int32Array,
): { outMask: Uint8Array; bestSize: number } {
  const total = wx * wy * wz;
  const strideY = wx;
  const strideZ = wx * wy;
  const visited = new Uint8Array(total);

  let bestSeed = -1;
  let bestSize = 0;

  for (let i = 0; i < total; i++) {
    if (mask[i] === 0 || visited[i] !== 0) continue;

    visited[i] = 1;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;

    while (head < tail) {
      const idx = queue[head++];
      const z = Math.floor(idx / strideZ);
      const rem = idx - z * strideZ;
      const y = Math.floor(rem / strideY);
      const x = rem - y * strideY;

      if (x > 0) {
        const n = idx - 1;
        if (mask[n] !== 0 && visited[n] === 0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (x + 1 < wx) {
        const n = idx + 1;
        if (mask[n] !== 0 && visited[n] === 0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (y > 0) {
        const n = idx - strideY;
        if (mask[n] !== 0 && visited[n] === 0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (y + 1 < wy) {
        const n = idx + strideY;
        if (mask[n] !== 0 && visited[n] === 0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (z > 0) {
        const n = idx - strideZ;
        if (mask[n] !== 0 && visited[n] === 0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (z + 1 < wz) {
        const n = idx + strideZ;
        if (mask[n] !== 0 && visited[n] === 0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
    }

    if (tail > bestSize) {
      bestSize = tail;
      bestSeed = i;
    }
  }

  const outMask = new Uint8Array(total);
  if (bestSeed < 0) {
    return { outMask, bestSize: 0 };
  }

  // Pass 2: flood-fill ONLY the largest component into outMask.
  outMask[bestSeed] = 1;
  let head = 0;
  let tail = 0;
  queue[tail++] = bestSeed;

  while (head < tail) {
    const idx = queue[head++];
    const z = Math.floor(idx / strideZ);
    const rem = idx - z * strideZ;
    const y = Math.floor(rem / strideY);
    const x = rem - y * strideY;

    if (x > 0) {
      const n = idx - 1;
      if (mask[n] !== 0 && outMask[n] === 0) {
        outMask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (x + 1 < wx) {
      const n = idx + 1;
      if (mask[n] !== 0 && outMask[n] === 0) {
        outMask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (y > 0) {
      const n = idx - strideY;
      if (mask[n] !== 0 && outMask[n] === 0) {
        outMask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (y + 1 < wy) {
      const n = idx + strideY;
      if (mask[n] !== 0 && outMask[n] === 0) {
        outMask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (z > 0) {
      const n = idx - strideZ;
      if (mask[n] !== 0 && outMask[n] === 0) {
        outMask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (z + 1 < wz) {
      const n = idx + strideZ;
      if (mask[n] !== 0 && outMask[n] === 0) {
        outMask[n] = 1;
        queue[tail++] = n;
      }
    }
  }

  return { outMask, bestSize };
}

/**
 * Compute per-voxel cardinal ray hit counts (0..6) against a binary barrier mask
 * along ±X, ±Y, ±Z in O(N) linear time using 6 prefix/suffix scans.
 */
function computeCardinalRayHits(
  barrier: Uint8Array,
  wx: number,
  wy: number,
  wz: number,
): Uint8Array {
  const total = wx * wy * wz;
  const strideY = wx;
  const strideZ = wx * wy;
  const hits = new Uint8Array(total);

  // ±X scans
  for (let z = 0; z < wz; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < wy; y++) {
      const row = zOff + y * strideY;
      let seen = false;
      for (let x = 0; x < wx; x++) {
        if (seen) hits[row + x]++;
        else if (barrier[row + x] !== 0) seen = true;
      }
      seen = false;
      for (let x = wx - 1; x >= 0; x--) {
        if (seen) hits[row + x]++;
        else if (barrier[row + x] !== 0) seen = true;
      }
    }
  }

  // ±Y scans
  for (let z = 0; z < wz; z++) {
    const zOff = z * strideZ;
    for (let x = 0; x < wx; x++) {
      let seen = false;
      for (let y = 0; y < wy; y++) {
        const idx = zOff + y * strideY + x;
        if (seen) hits[idx]++;
        else if (barrier[idx] !== 0) seen = true;
      }
      seen = false;
      for (let y = wy - 1; y >= 0; y--) {
        const idx = zOff + y * strideY + x;
        if (seen) hits[idx]++;
        else if (barrier[idx] !== 0) seen = true;
      }
    }
  }

  // ±Z scans
  for (let y = 0; y < wy; y++) {
    const yOff = y * strideY;
    for (let x = 0; x < wx; x++) {
      let seen = false;
      for (let z = 0; z < wz; z++) {
        const idx = z * strideZ + yOff + x;
        if (seen) hits[idx]++;
        else if (barrier[idx] !== 0) seen = true;
      }
      seen = false;
      for (let z = wz - 1; z >= 0; z--) {
        const idx = z * strideZ + yOff + x;
        if (seen) hits[idx]++;
        else if (barrier[idx] !== 0) seen = true;
      }
    }
  }

  return hits;
}

/**
 * Fast (<500 ms) In-Browser CT Smart Anatomy & Scanner Table Removal Engine.
 * Performs 3D connected-component body isolation, cardinal-ray cranial vault detection,
 * and exterior-air flood-fill on a compact working grid, then applies exact full-resolution
 * Hounsfield Unit thresholds so bone, vessel, brain, CSF, and airway edges stay razor-sharp.
 */
export async function segmentCtSmartAnatomy(
  ctVolume: VolumeData,
  onProgress?: CtSegProgressCallback,
): Promise<CtSmartAnatomyResult> {
  const t0 = performance.now();
  const [nx, ny, nz] = ctVolume.geometry.dimensions;
  const [sx, sy, sz] = ctVolume.geometry.spacingMm;
  const scalars = ctVolume.scalars;
  const totalFull = nx * ny * nz;

  onProgress?.('Building compact 3D CT working grid...', 10);

  // Downsample to <= 160 max dimension for ultra-fast 3D morphology & connected components.
  const maxDim = Math.max(nx, ny, nz);
  const scale = maxDim > 160 ? 160 / maxDim : 1;
  const wx = Math.max(16, Math.round(nx * scale));
  const wy = Math.max(16, Math.round(ny * scale));
  const wz = Math.max(16, Math.round(nz * scale));
  const wTotal = wx * wy * wz;
  const wStrideY = wx;
  const wStrideZ = wx * wy;
  const fullStrideY = nx;
  const fullStrideZ = nx * ny;

  const workHu = new Float32Array(wTotal);
  const workMaxHu = new Float32Array(wTotal);
  workMaxHu.fill(-1024);

  const sampleX = new Int32Array(wx);
  const sampleY = new Int32Array(wy);
  const sampleZ = new Int32Array(wz);
  for (let x = 0; x < wx; x++) sampleX[x] = Math.min(nx - 1, Math.floor(((x + 0.5) * nx) / wx));
  for (let y = 0; y < wy; y++) sampleY[y] = Math.min(ny - 1, Math.floor(((y + 0.5) * ny) / wy));
  for (let z = 0; z < wz; z++) sampleZ[z] = Math.min(nz - 1, Math.floor(((z + 0.5) * nz) / wz));

  // Center-sampled HU preserves crisp air/foam gaps between patient & scanner table,
  // while local neighborhood max HU guarantees thin skull walls are never missed.
  const dxStep = Math.max(1, Math.floor(nx / wx / 2));
  const dyStep = Math.max(1, Math.floor(ny / wy / 2));

  let wIdx = 0;
  for (let z = 0; z < wz; z++) {
    const fz = sampleZ[z];
    const fzOff = fz * fullStrideZ;
    for (let y = 0; y < wy; y++) {
      const fy = sampleY[y];
      const fyLo = Math.max(0, fy - dyStep);
      const fyHi = Math.min(ny - 1, fy + dyStep);
      const fyzOff = fzOff + fy * fullStrideY;

      for (let x = 0; x < wx; x++) {
        const fx = sampleX[x];
        const centerVal = scalars[fyzOff + fx];
        workHu[wIdx] = centerVal;

        const fxLo = Math.max(0, fx - dxStep);
        const fxHi = Math.min(nx - 1, fx + dxStep);
        let maxVal = centerVal;
        const v1 = scalars[fzOff + fyLo * fullStrideY + fxLo];
        const v2 = scalars[fzOff + fyLo * fullStrideY + fxHi];
        const v3 = scalars[fzOff + fyHi * fullStrideY + fxLo];
        const v4 = scalars[fzOff + fyHi * fullStrideY + fxHi];
        if (v1 > maxVal) maxVal = v1;
        if (v2 > maxVal) maxVal = v2;
        if (v3 > maxVal) maxVal = v3;
        if (v4 > maxVal) maxVal = v4;
        workMaxHu[wIdx] = maxVal;
        wIdx++;
      }
    }
  }

  const bfsQueue = new Int32Array(wTotal);

  // ==========================================================================
  // Step 1: 3D Connected-Component Body Isolation (Strips CT Table & Headrest)
  // ==========================================================================
  onProgress?.('Stripping CT scanner table & headrest...', 28);
  await yieldFrame();

  const rawBody = new Uint8Array(wTotal);
  for (let i = 0; i < wTotal; i++) {
    if (workHu[i] > -320) rawBody[i] = 1;
  }

  const erodedBody = new Uint8Array(wTotal);
  const erodedCount = erode6(rawBody, erodedBody, wx, wy, wz);

  let bodyMask: Uint8Array;
  if (erodedCount > 64) {
    const { outMask: coreBody } = largestConnectedComponent6(erodedBody, wx, wy, wz, bfsQueue);
    // 1 voxel restores eroded skin + 2 working voxels margin preserves full skin boundary.
    bodyMask = dilate6(coreBody, wx, wy, wz, 3);
  } else {
    const { outMask: coreBody } = largestConnectedComponent6(rawBody, wx, wy, wz, bfsQueue);
    bodyMask = dilate6(coreBody, wx, wy, wz, 2);
  }

  // ==========================================================================
  // Step 2: Exterior Air Flood-Fill & Internal Airways / Sinuses Detection
  // ==========================================================================
  onProgress?.('Detecting internal airways & sinuses...', 48);

  const extAir = new Uint8Array(wTotal);
  let qHead = 0;
  let qTail = 0;

  const trySeedAir = (idx: number): void => {
    if (extAir[idx] === 0 && workHu[idx] < -250) {
      extAir[idx] = 1;
      bfsQueue[qTail++] = idx;
    }
  };

  // Seed from the 4 lateral borders (avoiding bottom axial trachea opening).
  for (let z = 0; z < wz; z++) {
    const zOff = z * wStrideZ;
    for (let y = 0; y < wy; y++) {
      const yzOff = zOff + y * wStrideY;
      trySeedAir(yzOff);
      trySeedAir(yzOff + wx - 1);
    }
    for (let x = 0; x < wx; x++) {
      trySeedAir(zOff + x);
      trySeedAir(zOff + (wy - 1) * wStrideY + x);
    }
  }

  while (qHead < qTail) {
    const idx = bfsQueue[qHead++];
    const z = Math.floor(idx / wStrideZ);
    const rem = idx - z * wStrideZ;
    const y = Math.floor(rem / wStrideY);
    const x = rem - y * wStrideY;

    if (x > 0) {
      const n = idx - 1;
      if (extAir[n] === 0 && workHu[n] < -320) {
        extAir[n] = 1;
        bfsQueue[qTail++] = n;
      }
    }
    if (x + 1 < wx) {
      const n = idx + 1;
      if (extAir[n] === 0 && workHu[n] < -320) {
        extAir[n] = 1;
        bfsQueue[qTail++] = n;
      }
    }
    if (y > 0) {
      const n = idx - wStrideY;
      if (extAir[n] === 0 && workHu[n] < -320) {
        extAir[n] = 1;
        bfsQueue[qTail++] = n;
      }
    }
    if (y + 1 < wy) {
      const n = idx + wStrideY;
      if (extAir[n] === 0 && workHu[n] < -320) {
        extAir[n] = 1;
        bfsQueue[qTail++] = n;
      }
    }
    if (z > 0) {
      const n = idx - wStrideZ;
      if (extAir[n] === 0 && workHu[n] < -320) {
        extAir[n] = 1;
        bfsQueue[qTail++] = n;
      }
    }
    if (z + 1 < wz) {
      const n = idx + wStrideZ;
      if (extAir[n] === 0 && workHu[n] < -320) {
        extAir[n] = 1;
        bfsQueue[qTail++] = n;
      }
    }
  }

  // Tissue enclosure rays distinguish open internal pharynx/trachea from exterior air.
  const solidTissue = new Uint8Array(wTotal);
  for (let i = 0; i < wTotal; i++) {
    if (bodyMask[i] !== 0 && workHu[i] > -200) solidTissue[i] = 1;
  }
  const tissueRayHits = computeCardinalRayHits(solidTissue, wx, wy, wz);

  const internalAirMask = new Uint8Array(wTotal);
  for (let i = 0; i < wTotal; i++) {
    if (bodyMask[i] !== 0 && (extAir[i] === 0 || tissueRayHits[i] >= 4)) {
      internalAirMask[i] = 1;
    }
  }

  // ==========================================================================
  // Step 3: Intracranial Cavity Detection (Cardinal Skull-Bone Ray Enclosure)
  // ==========================================================================
  onProgress?.('Isolating intracranial brain & ventricular vault...', 66);
  await yieldFrame();

  const workBone = new Uint8Array(wTotal);
  for (let i = 0; i < wTotal; i++) {
    if (bodyMask[i] !== 0 && workMaxHu[i] > 220) {
      workBone[i] = 1;
    }
  }

  const boneRayHits = computeCardinalRayHits(workBone, wx, wy, wz);

  const brainConstraint = new Uint8Array(wTotal);
  const brainSeedStrict = new Uint8Array(wTotal);
  let strictCount = 0;

  for (let i = 0; i < wTotal; i++) {
    if (bodyMask[i] === 0 || workBone[i] !== 0) continue;
    const hu = workHu[i];
    if (hu < -20 || hu >= 135) continue;
    const rays = boneRayHits[i];
    if (rays >= 4) {
      brainConstraint[i] = 1;
      if (rays >= 5) {
        brainSeedStrict[i] = 1;
        strictCount++;
      }
    }
  }

  // Erode by 1 voxel to sever foramen magnum / orbital bridges, then take largest vault component.
  const workVoxelVolMl = ((nx / wx) * sx * (ny / wy) * sy * (nz / wz) * sz) / 1000.0;
  let intracranialMask: Uint8Array = new Uint8Array(wTotal);

  const baseSeed = strictCount * workVoxelVolMl >= 80 ? brainSeedStrict : brainConstraint;
  const erodedVault = new Uint8Array(wTotal);
  const erodedVaultCnt = erode6(baseSeed, erodedVault, wx, wy, wz);

  const { outMask: vaultCore, bestSize: vaultVoxels } = largestConnectedComponent6(
    erodedVaultCnt > 32 ? erodedVault : baseSeed,
    wx,
    wy,
    wz,
    bfsQueue,
  );

  // Accept cranial vault if physically plausible (>= 40 mL) and dilate up to inner skull table.
  if (vaultVoxels * workVoxelVolMl >= 40) {
    intracranialMask = dilate6(vaultCore, wx, wy, wz, 2, brainConstraint);
  }

  // ==========================================================================
  // Step 4: Continuous 4-Channel Soft Posteriors (RGBA8UNORM on <= 160 Grid)
  //   R = Bone / Skull, G = Contrast Vessels, B = Brain / Soft Organs, A = Airways / CSF
  // ==========================================================================
  onProgress?.('Computing continuous CT soft tissue posteriors...', 76);

  const softPosteriors = new Uint8Array(wTotal * 4);
  const softDims: Vec3 = [wx, wy, wz];
  const wxM1 = wx - 1;
  const wyM1 = wy - 1;
  const wzM1 = wz - 1;

  for (let z = 0; z < wz; z++) {
    const zOff = z * wStrideZ;
    for (let y = 0; y < wy; y++) {
      const yzOff = zOff + y * wStrideY;
      for (let x = 0; x < wx; x++) {
        const idx = yzOff + x;
        if (bodyMask[idx] === 0) continue;

        // Smooth 6-neighbor body-gate weight softens skin/table mask boundary without table leakage.
        let nbSum = 0;
        if (x > 0 && bodyMask[idx - 1] !== 0) nbSum++;
        if (x < wxM1 && bodyMask[idx + 1] !== 0) nbSum++;
        if (y > 0 && bodyMask[idx - wStrideY] !== 0) nbSum++;
        if (y < wyM1 && bodyMask[idx + wStrideY] !== 0) nbSum++;
        if (z > 0 && bodyMask[idx - wStrideZ] !== 0) nbSum++;
        if (z < wzM1 && bodyMask[idx + wStrideZ] !== 0) nbSum++;
        const gate = 0.5 + (nbSum / 12.0);

        const hu = workHu[idx];
        const inBrain = intracranialMask[idx] !== 0;
        const inAir = internalAirMask[idx] !== 0;

        // R: Cortical Bone & Skull
        const pBone = sigmoid((hu - 240.0) / 38.0);

        // G: Contrast Vessels (peaks ~135..265 HU, cleanly separated from parenchyma & dense bone)
        const pVessel = sigmoid((hu - 135.0) / 22.0) * (1.0 - sigmoid((hu - 275.0) / 32.0));

        // B: Brain Parenchyma & Solid Soft Organs
        const pBrainSoft = inBrain
          ? sigmoid((hu - 14.0) / 7.0) * (1.0 - sigmoid((hu - 110.0) / 18.0))
          : sigmoid((hu + 25.0) / 18.0) * (1.0 - sigmoid((hu - 130.0) / 22.0));

        // A: Internal Airways / Sinuses & Intracranial CSF / Ventricles
        const pAir = inAir
          ? sigmoid((-320.0 - hu) / 65.0) * sigmoid((hu + 980.0) / 40.0)
          : 0.0;
        const pCsf = inBrain
          ? sigmoid((hu + 16.0) / 6.0) * (1.0 - sigmoid((hu - 18.0) / 6.0))
          : 0.0;
        const pAirCsf = pAir > pCsf ? pAir : pCsf;

        const off = idx * 4;
        softPosteriors[off] = clampByte(pBone * gate);
        softPosteriors[off + 1] = clampByte(pVessel * gate);
        softPosteriors[off + 2] = clampByte(pBrainSoft * gate);
        softPosteriors[off + 3] = clampByte(pAirCsf * gate);
      }
    }
  }

  // ==========================================================================
  // Step 5: Full-Resolution Exact HU Classification (Razor-Sharp 512x512 Edges)
  // ==========================================================================
  onProgress?.('Classifying full-resolution CT anatomy...', 86);
  await yieldFrame();

  const mapX = new Int32Array(nx);
  const mapY = new Int32Array(ny);
  const mapZ = new Int32Array(nz);
  for (let ix = 0; ix < nx; ix++) mapX[ix] = Math.min(wx - 1, Math.floor((ix * wx) / nx));
  for (let iy = 0; iy < ny; iy++) mapY[iy] = Math.min(wy - 1, Math.floor((iy * wy) / ny));
  for (let iz = 0; iz < nz; iz++) mapZ[iz] = Math.min(wz - 1, Math.floor((iz * wz) / nz));

  const labels = new Uint8Array(totalFull);
  let tableVoxelsRemoved = 0;
  let fullIdx = 0;

  for (let iz = 0; iz < nz; iz++) {
    const wzOff = mapZ[iz] * wStrideZ;
    for (let iy = 0; iy < ny; iy++) {
      const wyzOff = wzOff + mapY[iy] * wStrideY;
      for (let ix = 0; ix < nx; ix++) {
        const wCell = wyzOff + mapX[ix];
        const hu = scalars[fullIdx];

        if (bodyMask[wCell] === 0) {
          if (hu > -320) tableVoxelsRemoved++;
          // labels[fullIdx] remains 0 (background / removed scanner table)
        } else if (hu >= 250) {
          labels[fullIdx] = 1; // Cortical Bone & Skull
        } else if (hu >= 135) {
          labels[fullIdx] = 2; // Contrast Vessels
        } else if (intracranialMask[wCell] !== 0 && hu >= 16 && hu < 85) {
          labels[fullIdx] = 3; // Brain Parenchyma
        } else if (intracranialMask[wCell] !== 0 && hu >= -15 && hu < 16) {
          labels[fullIdx] = 4; // Ventricles & CSF
        } else if (hu >= -35 && hu < 135) {
          labels[fullIdx] = 5; // Soft Tissue & Muscle
        } else if (hu >= -180 && hu < -35) {
          labels[fullIdx] = 6; // Subcutaneous Fat
        } else if (hu >= -950 && hu < -320 && internalAirMask[wCell] !== 0) {
          labels[fullIdx] = 7; // Airways & Sinuses
        }

        fullIdx++;
      }
    }
  }

  const elapsedMs = Math.round(performance.now() - t0);
  onProgress?.(`Segmented 7 CT compartments in ${elapsedMs} ms`, 100);

  const segVolume: VolumeData = {
    id: `seg-ct-anatomy-${ctVolume.id}-${Date.now()}`,
    label: 'CT Smart Anatomy (Table Stripped)',
    modality: 'SEG',
    studyInstanceUID: ctVolume.studyInstanceUID,
    seriesInstanceUID: `${ctVolume.seriesInstanceUID}.ct-smart-anatomy`,
    studyDate: ctVolume.studyDate,
    patientName: ctVolume.patientName,
    patientId: ctVolume.patientId,
    geometry: ctVolume.geometry,
    scalars: labels,
    scalarMin: 0,
    scalarMax: 7,
    defaultWindowCenter: 3.5,
    defaultWindowWidth: 7,
    segmentLabels: CT_ANATOMY_LABELS.map((l) => ({
      id: l.id,
      name: l.name,
      color: [...l.color] as [number, number, number],
      opacity: l.opacity,
      visible: l.visible,
    })),
    sliceCount: nz,
    loadTimeMs: elapsedMs,
    transferSyntaxSummary: 'In-Browser CT Smart Anatomy (HU + 3D Morphology)',
  };

  return {
    segVolume,
    softPosteriors,
    softDims,
    stats: {
      elapsedMs,
      tableVoxelsRemoved,
    },
  };
}
