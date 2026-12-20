// Linked 3-Axis Oblique MPR WebGPU Shader
// Renders Axial (0), Coronal (1), and Sagittal (2) slices directly from the
// 32^3 -> 34^3 ghost-bordered Brick Atlas + Page Table with:
// - Physical aspect-ratio preservation (spacingMm * volumeDims)
// - Clinical Window/Level grayscale mapping
// - Slab MIP / MinIP blending along the plane normal
// - Co-registered PET SUV fusion overlay via ctUvwToPetUvw
// - Segmentation mask overlay with translucent fill + 1-px contour edge detection
// - Crisp 1-px color-coded synchronized crosshairs with a 12-px center gap

const BRICK_SIZE: f32 = 32.0;
const PADDED_BRICK_SIZE: f32 = 34.0;

struct MprUniforms {
  ctUvwToPetUvw: mat4x4<f32>,
  ctUvwToSegUvw: mat4x4<f32>,
  volumeDims: vec3<f32>,
  huShift: f32,
  spacingMm: vec3<f32>,
  emptyScalar: f32,
  gridDims: vec3<f32>,
  windowCenter: f32,
  atlasBrickDims: vec3<f32>,
  windowWidth: f32,
  crosshairUvw: vec3<f32>,
  mprSlabMm: f32,
  canvasSize: vec2<f32>,
  dpr: f32,
  petOpacity: f32,
  petSuvMin: f32,
  petSuvMax: f32,
  segOpacity: f32,
  planeIndex: u32, // 0 = axial, 1 = coronal, 2 = sagittal
  blendMode: u32,  // 0 = slice, 1 = mip, 2 = minip
  petEnabled: u32,
  segEnabled: u32,
  hasVolume: u32,
};

@group(0) @binding(0) var<uniform> u: MprUniforms;
@group(0) @binding(1) var atlasTex: texture_3d<f32>;
@group(0) @binding(2) var pageTableTex: texture_3d<u32>;
@group(0) @binding(3) var petTex: texture_3d<f32>;
@group(0) @binding(4) var segTex: texture_3d<u32>;
@group(0) @binding(5) var petLutTex: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> segPalette: array<vec4<f32>>;
@group(0) @binding(7) var linearSampler: sampler;
@group(0) @binding(8) var segSmoothTex: texture_3d<f32>;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) screenUv: vec2<f32>,
};

@vertex
fn vertMain(@builtin(vertex_index) vid: u32) -> VertexOut {
  // Fullscreen triangle covering NDC [-1, 1]^2
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = pos[vid];
  var out: VertexOut;
  out.position = vec4<f32>(p, 0.0, 1.0);
  // Top-left origin screenUv: (0,0) top-left, (1,1) bottom-right
  out.screenUv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

// Physical extent (mm) of the current MPR slice: (extentX, extentY, normalExtent)
fn getPlaneExtentsMm() -> vec3<f32> {
  let phys = max(u.volumeDims * u.spacingMm, vec3<f32>(1e-3));
  if (u.planeIndex == 0u) {
    // Axial: X (R->L), Y (A->P), normal Z
    return vec3<f32>(phys.x, phys.y, phys.z);
  } else if (u.planeIndex == 1u) {
    // Coronal: X (R->L), Z (S->I), normal Y
    return vec3<f32>(phys.x, phys.z, phys.y);
  } else {
    // Sagittal: Y (A->P), Z (S->I), normal X
    return vec3<f32>(phys.y, phys.z, phys.x);
  }
}

fn getNormalSpacingMm() -> f32 {
  if (u.planeIndex == 0u) {
    return max(u.spacingMm.z, 1e-3);
  } else if (u.planeIndex == 1u) {
    return max(u.spacingMm.y, 1e-3);
  } else {
    return max(u.spacingMm.x, 1e-3);
  }
}

fn getNormalAxisDir() -> vec3<f32> {
  if (u.planeIndex == 0u) {
    return vec3<f32>(0.0, 0.0, 1.0);
  } else if (u.planeIndex == 1u) {
    return vec3<f32>(0.0, 1.0, 0.0);
  } else {
    return vec3<f32>(1.0, 0.0, 0.0);
  }
}

// Aspect-preserving scale factors mapping centered screenUv -> planeUv
fn getAspectScale() -> vec2<f32> {
  let ext = getPlaneExtentsMm();
  let physAspect = ext.x / max(ext.y, 1e-4);
  let canvasAspect = u.canvasSize.x / max(u.canvasSize.y, 1.0);
  if (canvasAspect > physAspect) {
    return vec2<f32>(canvasAspect / physAspect, 1.0);
  }
  return vec2<f32>(1.0, physAspect / max(canvasAspect, 1e-4));
}

fn planeUvToVolumeUvw(planeUv: vec2<f32>) -> vec3<f32> {
  if (u.planeIndex == 0u) {
    // Axial: U = x, V = y, W = crosshair.z
    return vec3<f32>(planeUv.x, planeUv.y, u.crosshairUvw.z);
  } else if (u.planeIndex == 1u) {
    // Coronal: U = x, V = crosshair.y, W = 1 - y (Superior at top)
    return vec3<f32>(planeUv.x, u.crosshairUvw.y, 1.0 - planeUv.y);
  } else {
    // Sagittal: U = crosshair.x, V = x, W = 1 - y (Superior at top)
    return vec3<f32>(u.crosshairUvw.x, planeUv.x, 1.0 - planeUv.y);
  }
}

fn getCrosshairPlaneUv() -> vec2<f32> {
  if (u.planeIndex == 0u) {
    return vec2<f32>(u.crosshairUvw.x, u.crosshairUvw.y);
  } else if (u.planeIndex == 1u) {
    return vec2<f32>(u.crosshairUvw.x, 1.0 - u.crosshairUvw.z);
  } else {
    return vec2<f32>(u.crosshairUvw.y, 1.0 - u.crosshairUvw.z);
  }
}

// Seamless hardware trilinear sampling from 32^3 -> 34^3 ghost-bordered Brick Atlas
fn sampleBrickedVolume(uvw: vec3<f32>) -> f32 {
  if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
    return u.emptyScalar;
  }

  let voxelPos = clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0)) * u.volumeDims;
  let maxBrick = max(vec3<i32>(u.gridDims) - vec3<i32>(1), vec3<i32>(0));
  let brickCoord = clamp(vec3<i32>(floor(voxelPos / BRICK_SIZE)), vec3<i32>(0), maxBrick);

  let pageEntry = textureLoad(pageTableTex, brickCoord, 0);
  if (pageEntry.a == 0u) {
    return u.emptyScalar;
  }

  let localVoxel = clamp(
    voxelPos - vec3<f32>(brickCoord) * BRICK_SIZE,
    vec3<f32>(0.0),
    vec3<f32>(BRICK_SIZE),
  );
  // Exact +1.0 ghost-border offset for seamless hardware trilinear filtering across brick faces
  let atlasTexel = vec3<f32>(pageEntry.xyz) * PADDED_BRICK_SIZE + localVoxel + vec3<f32>(1.0);
  let atlasUvw = atlasTexel / max(u.atlasBrickDims * PADDED_BRICK_SIZE, vec3<f32>(1.0));
  let sampledF16 = textureSampleLevel(atlasTex, linearSampler, atlasUvw, 0.0).r;
  return sampledF16 - u.huShift;
}

fn samplePetSuv(ctUvw: vec3<f32>) -> f32 {
  let h = u.ctUvwToPetUvw * vec4<f32>(ctUvw, 1.0);
  let petUvw = h.xyz / max(abs(h.w), 1e-6);
  if (any(petUvw < vec3<f32>(0.0)) || any(petUvw > vec3<f32>(1.0))) {
    return 0.0;
  }
  return textureSampleLevel(petTex, linearSampler, petUvw, 0.0).r;
}

fn sampleSegSmooth(ctUvw: vec3<f32>) -> vec2<f32> {
  if (any(ctUvw < vec3<f32>(0.0)) || any(ctUvw > vec3<f32>(1.0))) {
    return vec2<f32>(0.0);
  }
  let h = u.ctUvwToSegUvw * vec4<f32>(ctUvw, 1.0);
  let segUvw = h.xyz / max(abs(h.w), 1e-6);
  if (any(segUvw < vec3<f32>(0.0)) || any(segUvw > vec3<f32>(1.0))) {
    return vec2<f32>(0.0);
  }
  return textureSampleLevel(segSmoothTex, linearSampler, segUvw, 0.0).rg;
}

fn sampleSegLabel(ctUvw: vec3<f32>) -> u32 {
  if (any(ctUvw < vec3<f32>(0.0)) || any(ctUvw > vec3<f32>(1.0))) {
    return 0u;
  }
  let h = u.ctUvwToSegUvw * vec4<f32>(ctUvw, 1.0);
  let segUvw = h.xyz / max(abs(h.w), 1e-6);
  if (any(segUvw < vec3<f32>(0.0)) || any(segUvw > vec3<f32>(1.0))) {
    return 0u;
  }
  let dims = vec3<i32>(textureDimensions(segTex));
  let coord = clamp(vec3<i32>(floor(segUvw * vec3<f32>(dims))), vec3<i32>(0), max(dims - vec3<i32>(1), vec3<i32>(0)));
  return textureLoad(segTex, coord, 0).r;
}

fn sampleSegNearestVisibleLabel(ctUvw: vec3<f32>) -> u32 {
  let cId = sampleSegLabel(ctUvw);
  if (cId > 0u && cId < arrayLength(&segPalette) && segPalette[cId].a > 0.005) {
    return cId;
  }
  let h = u.ctUvwToSegUvw * vec4<f32>(ctUvw, 1.0);
  let segUvw = h.xyz / max(abs(h.w), 1e-6);
  if (any(segUvw < vec3<f32>(0.0)) || any(segUvw > vec3<f32>(1.0))) {
    return 0u;
  }
  let dims = vec3<f32>(textureDimensions(segTex));
  let smoothDims = max(vec3<f32>(textureDimensions(segSmoothTex)), vec3<f32>(1.0));
  let dimsMax = max(vec3<i32>(dims) - vec3<i32>(1), vec3<i32>(0));
  let coord = clamp(vec3<i32>(floor(segUvw * dims)), vec3<i32>(0), dimsMax);
  let step = max(vec3<i32>(1), vec3<i32>(ceil(dims / smoothDims)));

  var bestId: u32 = 0u;
  var bestA: f32 = 0.0;
  let offsets = array<vec3<i32>, 6>(
    vec3<i32>(step.x, 0, 0),
    vec3<i32>(-step.x, 0, 0),
    vec3<i32>(0, step.y, 0),
    vec3<i32>(0, -step.y, 0),
    vec3<i32>(0, 0, step.z),
    vec3<i32>(0, 0, -step.z),
  );
  for (var k: i32 = 0; k < 6; k = k + 1) {
    let nid = textureLoad(segTex, clamp(coord + offsets[k], vec3<i32>(0), dimsMax), 0).r;
    if (nid > 0u && nid < arrayLength(&segPalette)) {
      let a = segPalette[nid].a;
      if (a > bestA) {
        bestA = a;
        bestId = nid;
      }
    }
  }
  return bestId;
}

@fragment
fn fragMain(in: VertexOut) -> @location(0) vec4<f32> {
  // Anatomical orientation tint colors:
  // Axial = mauve, Coronal = cyan, Sagittal = amber
  let colAxial = vec3<f32>(0.76, 0.52, 0.86);
  let colCoronal = vec3<f32>(0.24, 0.82, 0.90);
  let colSagittal = vec3<f32>(0.96, 0.72, 0.26);

  var planeTint = colAxial;
  var hLineColor = colCoronal;
  var vLineColor = colSagittal;
  if (u.planeIndex == 1u) {
    planeTint = colCoronal;
    hLineColor = colAxial;
    vLineColor = colSagittal;
  } else if (u.planeIndex == 2u) {
    planeTint = colSagittal;
    hLineColor = colAxial;
    vLineColor = colCoronal;
  }

  // Subtle dark obsidian backdrop with gentle orientation tint
  let bgBase = mix(vec3<f32>(0.032, 0.035, 0.044), planeTint, 0.035);
  var rgb = bgBase;

  let aspectScale = getAspectScale();
  let planeUv = vec2<f32>(0.5, 0.5) + (in.screenUv - vec2<f32>(0.5, 0.5)) * aspectScale;
  let insideSlice = all(planeUv >= vec2<f32>(0.0)) && all(planeUv <= vec2<f32>(1.0));

  if (u.hasVolume != 0u && insideSlice) {
    let baseUvw = planeUvToVolumeUvw(planeUv);
    let extents = getPlaneExtentsMm();
    let normalExtentMm = extents.z;
    let normalSpacingMm = getNormalSpacingMm();
    let normalDir = getNormalAxisDir();

    var scalarVal = sampleBrickedVolume(baseUvw);
    var petSuv = 0.0;
    if (u.petEnabled != 0u) {
      petSuv = samplePetSuv(baseUvw);
    }

    // Slab MIP (1) / MinIP (2) along the plane normal across mprSlabMm
    if (u.blendMode != 0u && u.mprSlabMm > 0.05) {
      let halfSlabUvw = (0.5 * u.mprSlabMm) / max(normalExtentMm, 1e-4);
      let stepMm = max(normalSpacingMm * 0.75, 0.25);
      let numSteps = clamp(i32(ceil(u.mprSlabMm / stepMm)), 2, 64);

      if (u.blendMode == 1u) {
        var maxVal = -1e9;
        var maxPet = 0.0;
        for (var i: i32 = 0; i <= numSteps; i = i + 1) {
          let t = (f32(i) / f32(numSteps)) * 2.0 - 1.0;
          let sampleUvw = baseUvw + normalDir * (t * halfSlabUvw);
          if (all(sampleUvw >= vec3<f32>(0.0)) && all(sampleUvw <= vec3<f32>(1.0))) {
            maxVal = max(maxVal, sampleBrickedVolume(sampleUvw));
            if (u.petEnabled != 0u) {
              maxPet = max(maxPet, samplePetSuv(sampleUvw));
            }
          }
        }
        if (maxVal > -1e8) {
          scalarVal = maxVal;
        }
        petSuv = maxPet;
      } else if (u.blendMode == 2u) {
        var minVal = 1e9;
        for (var i: i32 = 0; i <= numSteps; i = i + 1) {
          let t = (f32(i) / f32(numSteps)) * 2.0 - 1.0;
          let sampleUvw = baseUvw + normalDir * (t * halfSlabUvw);
          if (all(sampleUvw >= vec3<f32>(0.0)) && all(sampleUvw <= vec3<f32>(1.0))) {
            minVal = min(minVal, sampleBrickedVolume(sampleUvw));
          }
        }
        if (minVal < 1e8) {
          scalarVal = minVal;
        }
      }
    }

    // Exact clinical Window / Level grayscale mapping
    let wlMin = u.windowCenter - u.windowWidth * 0.5;
    let gray = clamp((scalarVal - wlMin) / max(u.windowWidth, 1.0), 0.0, 1.0);
    rgb = vec3<f32>(gray, gray, gray);

    // Co-registered PET SUV fusion overlay
    if (u.petEnabled != 0u && u.petOpacity > 0.001) {
      let suvRange = max(u.petSuvMax - u.petSuvMin, 1e-4);
      let suvNorm = clamp((petSuv - u.petSuvMin) / suvRange, 0.0, 1.0);
      if (suvNorm > 0.004) {
        let petSample = textureSampleLevel(petLutTex, linearSampler, vec2<f32>(suvNorm, 0.5), 0.0);
        let alpha = clamp(petSample.a * u.petOpacity, 0.0, 1.0);
        rgb = mix(rgb, petSample.rgb, alpha);
      }
    }

    // Segmentation mask overlay: organic smooth-isosurface fill + crisp anti-aliased contour
    if (u.segEnabled != 0u && u.segOpacity > 0.001) {
      let smC = sampleSegSmooth(baseUvw);
      let insideSmooth = smC.x >= 0.46 && smC.y > 0.004;
      if (insideSmooth) {
        let labelC = sampleSegNearestVisibleLabel(baseUvw);
        if (labelC > 0u && labelC < arrayLength(&segPalette)) {
          let segCol = segPalette[labelC];
          if (segCol.a > 0.001) {
            let pxStep = (aspectScale * max(u.dpr, 1.0)) / max(u.canvasSize, vec2<f32>(1.0));
            let smL = sampleSegSmooth(planeUvToVolumeUvw(planeUv - vec2<f32>(pxStep.x, 0.0))).x;
            let smR = sampleSegSmooth(planeUvToVolumeUvw(planeUv + vec2<f32>(pxStep.x, 0.0))).x;
            let smU = sampleSegSmooth(planeUvToVolumeUvw(planeUv - vec2<f32>(0.0, pxStep.y))).x;
            let smD = sampleSegSmooth(planeUvToVolumeUvw(planeUv + vec2<f32>(0.0, pxStep.y))).x;

            let isOuterEdge = (smL < 0.46) || (smR < 0.46) || (smU < 0.46) || (smD < 0.46);
            // Also draw clean contour between adjacent multi-organ segments (e.g. GTV-1 inside Lung)
            let rawC = sampleSegLabel(baseUvw);
            var isInnerEdge = false;
            if (rawC == labelC) {
              let rawL = sampleSegLabel(planeUvToVolumeUvw(planeUv - vec2<f32>(pxStep.x, 0.0)));
              let rawR = sampleSegLabel(planeUvToVolumeUvw(planeUv + vec2<f32>(pxStep.x, 0.0)));
              let rawU = sampleSegLabel(planeUvToVolumeUvw(planeUv - vec2<f32>(0.0, pxStep.y)));
              let rawD = sampleSegLabel(planeUvToVolumeUvw(planeUv + vec2<f32>(0.0, pxStep.y)));
              isInnerEdge =
                (rawL > 0u && rawL != rawC) ||
                (rawR > 0u && rawR != rawC) ||
                (rawU > 0u && rawU != rawC) ||
                (rawD > 0u && rawD != rawC);
            }

            if (isOuterEdge || isInnerEdge) {
              let contourColor = min(segCol.rgb * 1.25 + vec3<f32>(0.08), vec3<f32>(1.0));
              let edgeAlpha = clamp(max(segCol.a, 0.85) * min(1.0, u.segOpacity * 1.35 + 0.25), 0.0, 0.98);
              rgb = mix(rgb, contourColor, edgeAlpha);
            } else {
              let fillAlpha = clamp(segCol.a * u.segOpacity * 0.28, 0.0, 0.68);
              rgb = mix(rgb, segCol.rgb, fillAlpha);
            }
          }
        }
      }
    }
  }

  // Synchronized anatomical crosshairs with 12-px center gap (6 CSS px half-gap)
  if (u.hasVolume != 0u) {
    let crossPlaneUv = getCrosshairPlaneUv();
    let crossScreenUv = vec2<f32>(0.5, 0.5) + (crossPlaneUv - vec2<f32>(0.5, 0.5)) / aspectScale;
    let crossPx = crossScreenUv * u.canvasSize;
    let fragPx = in.position.xy;

    let dx = abs(fragPx.x - crossPx.x);
    let dy = abs(fragPx.y - crossPx.y);
    let dprSafe = max(u.dpr, 1.0);
    let lineHalfW = max(0.55, 0.55 * dprSafe);
    let gapHalfPx = 6.0 * dprSafe; // 12 CSS px total center gap

    let lineOpacity = select(0.32, 0.82, insideSlice);
    if (dy <= lineHalfW && dx >= gapHalfPx) {
      rgb = mix(rgb, hLineColor, lineOpacity);
    }
    if (dx <= lineHalfW && dy >= gapHalfPx) {
      rgb = mix(rgb, vLineColor, lineOpacity);
    }
  }

  // Subtle 1-px anatomical orientation border accent along the top edge
  let borderPx = max(1.5, 1.5 * max(u.dpr, 1.0));
  if (in.position.y <= borderPx) {
    rgb = mix(rgb, planeTint, 0.65);
  }

  return vec4<f32>(rgb, 1.0);
}
