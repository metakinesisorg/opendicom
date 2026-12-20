// Kinesis DICOM - Albedo-Demodulated Volumetric SVGF À-Trous Wavelet Denoiser & ACES Filmic Tonemapper
// Entry points:
//  - atrousMain (@compute @workgroup_size(8, 8)): 3-pass edge-stopping à-trous filter (step = 1, 2, 4)
//    Pass 0 (step=1): demodulates raw HDR radiance by primary albedo so anatomical textures never blur
//    Pass 1 (step=2): filters pure demodulated illumination guided by normal, depth & history
//    Pass 2 (step=4): filters illumination and remodulates by primary albedo into crisp HDR output
//  - vsFullscreen (@vertex) + fsTonemap (@fragment): ACES Filmic HDR tonemap + studio vignette + linear-to-sRGB.

struct SvgfUniforms {
  width: u32,
  height: u32,
  stepSize: u32,
  sampleCount: u32,

  denoiserEnabled: u32,
  encodeSrgb: u32,
  fullWidth: u32,
  fullHeight: u32,

  exposure: f32,
  phiColor: f32,
  phiNormal: f32,
  phiDepth: f32,
};

@group(0) @binding(0) var<uniform> params: SvgfUniforms;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var gbufTex: texture_2d<f32>;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var albedoTex: texture_2d<f32>;

fn luminance(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn safeDemod(color: vec3<f32>, alb: vec4<f32>) -> vec3<f32> {
  if (alb.a > 0.5) {
    return color / max(alb.rgb, vec3<f32>(0.08));
  }
  return color;
}

fn safeRemod(lighting: vec3<f32>, alb: vec4<f32>) -> vec3<f32> {
  if (alb.a > 0.5) {
    return lighting * max(alb.rgb, vec3<f32>(0.08));
  }
  return lighting;
}

// ---------------------------------------------------------------------------
// Albedo-Demodulated Edge-Stopping À-Trous Wavelet Denoise Pass (5x5 B3-spline)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8)
fn atrousMain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let width = params.width;
  let height = params.height;
  if (gid.x >= width || gid.y >= height) {
    return;
  }

  let px = vec2<i32>(i32(gid.x), i32(gid.y));
  let centerSample = textureLoad(srcTex, px, 0);
  let centerRaw = centerSample.rgb;
  let effectiveHistory = max(f32(max(1u, params.sampleCount)), centerSample.a);

  // Bypass filtering when denoiser is disabled or convergence threshold (>= 24 spp) is reached
  if (params.denoiserEnabled == 0u || params.sampleCount >= 24u) {
    textureStore(dstTex, px, vec4<f32>(centerRaw, effectiveHistory));
    return;
  }

  let isFirstPass = params.stepSize == 1u;
  let isFinalPass = params.stepSize >= 4u;

  let centerAlb = textureLoad(albedoTex, px, 0);
  let centerColor = select(centerRaw, safeDemod(centerRaw, centerAlb), isFirstPass);

  let centerGbuf = textureLoad(gbufTex, px, 0);
  let centerNormal = centerGbuf.xyz;
  let centerDepth = centerGbuf.w;
  let centerLum = luminance(centerColor);
  let centerIsBg = centerDepth <= 1e-5;
  let centerDemodValid = centerAlb.a > 0.5;

  // Taper filter strength smoothly using effective history (temporal reprojection + stationary spp)
  let taper = clamp(1.0 - (effectiveHistory - 1.0) / 23.0, 0.0, 1.0);
  let stepI = i32(max(1u, params.stepSize));
  let stepF = f32(stepI);

  let sigmaColor = max(0.03, params.phiColor * mix(0.20, 1.15, taper) * (1.0 + 0.32 * centerLum));
  let sigmaDepth = max(1e-4, params.phiDepth * stepF);
  let normalPower = max(4.0, params.phiNormal);

  // 1D B3-spline weights: [1/16, 1/4, 3/8, 1/4, 1/16]
  var kernel = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);

  var sumColor = centerColor * (0.375 * 0.375);
  var sumWeight: f32 = 0.375 * 0.375;

  let maxCoord = vec2<i32>(i32(width) - 1, i32(height) - 1);

  for (var ky: i32 = -2; ky <= 2; ky = ky + 1) {
    let wy = kernel[ky + 2];
    for (var kx: i32 = -2; kx <= 2; kx = kx + 1) {
      if (kx == 0 && ky == 0) {
        continue;
      }
      let q = clamp(px + vec2<i32>(kx * stepI, ky * stepI), vec2<i32>(0), maxCoord);
      let qRaw = textureLoad(srcTex, q, 0).rgb;
      let qGbuf = textureLoad(gbufTex, q, 0);
      let qNormal = qGbuf.xyz;
      let qDepth = qGbuf.w;
      let qIsBg = qDepth <= 1e-5;

      // Preserve razor-sharp silhouette edges between anatomy and studio backdrop
      if (centerIsBg != qIsBg) {
        continue;
      }

      let qAlb = textureLoad(albedoTex, q, 0);
      let qDemodValid = qAlb.a > 0.5;
      // Do not mix across demodulated volume vs non-demodulated cut-face / glass shells
      if (centerDemodValid != qDemodValid) {
        continue;
      }

      let qColor = select(qRaw, safeDemod(qRaw, qAlb), isFirstPass);
      var w = kernel[kx + 2] * wy;

      // Illumination edge-stopping weight
      let lumDiff = abs(centerLum - luminance(qColor));
      let colDiff = length(centerColor - qColor);
      let wColor = exp(-(lumDiff * 0.65 + colDiff * 0.35) / sigmaColor);
      w = w * wColor;

      if (!centerIsBg) {
        // Depth edge-stopping weight
        let depthDiff = abs(centerDepth - qDepth);
        let wDepth = exp(-depthDiff / sigmaDepth);

        // Normal edge-stopping weight
        let nDot = clamp(dot(centerNormal, qNormal), 0.0, 1.0);
        let wNormal = pow(nDot, normalPower);

        w = w * wDepth * wNormal;
      }

      sumColor = sumColor + qColor * w;
      sumWeight = sumWeight + w;
    }
  }

  let filtered = sumColor / max(1e-5, sumWeight);
  // Blend smoothly back toward unfiltered progressive mean as sampleCount climbs
  let outLighting = mix(centerColor, filtered, clamp(taper * 1.15, 0.0, 1.0));
  let finalRgb = select(outLighting, safeRemod(outLighting, centerAlb), isFinalPass);
  textureStore(dstTex, px, vec4<f32>(finalRgb, effectiveHistory));
}

// ---------------------------------------------------------------------------
// Fullscreen ACES Filmic Tonemap + Dark-Room Vignette + Linear-to-sRGB Pass
// ---------------------------------------------------------------------------
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsFullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn acesFilmic(x: vec3<f32>) -> vec3<f32> {
  let a: f32 = 2.51;
  let b: f32 = 0.03;
  let c: f32 = 2.43;
  let d: f32 = 0.59;
  let e: f32 = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linearToSrgbChannel(c: f32) -> f32 {
  let clamped = clamp(c, 0.0, 1.0);
  if (clamped <= 0.0031308) {
    return clamped * 12.92;
  }
  return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

fn linearToSrgb(rgb: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    linearToSrgbChannel(rgb.r),
    linearToSrgbChannel(rgb.g),
    linearToSrgbChannel(rgb.b),
  );
}

@fragment
fn fsTonemap(in: VsOut) -> @location(0) vec4<f32> {
  let activeW = max(1u, params.width);
  let activeH = max(1u, params.height);
  let maxCoord = vec2<i32>(i32(activeW) - 1, i32(activeH) - 1);

  var hdr: vec3<f32>;
  if (activeW < params.fullWidth || activeH < params.fullHeight) {
    // Smooth 2x2 bilinear upscale from active interactive sub-region (zero texture reallocation)
    let coord = in.uv * vec2<f32>(f32(activeW), f32(activeH)) - vec2<f32>(0.5);
    let p0 = clamp(vec2<i32>(floor(coord)), vec2<i32>(0), maxCoord);
    let p1 = min(p0 + vec2<i32>(1), maxCoord);
    let f = clamp(coord - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));

    let c00 = max(vec3<f32>(0.0), textureLoad(srcTex, vec2<i32>(p0.x, p0.y), 0).rgb);
    let c10 = max(vec3<f32>(0.0), textureLoad(srcTex, vec2<i32>(p1.x, p0.y), 0).rgb);
    let c01 = max(vec3<f32>(0.0), textureLoad(srcTex, vec2<i32>(p0.x, p1.y), 0).rgb);
    let c11 = max(vec3<f32>(0.0), textureLoad(srcTex, vec2<i32>(p1.x, p1.y), 0).rgb);
    hdr = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
  } else {
    let px = clamp(
      vec2<i32>(
        i32(floor(in.uv.x * f32(activeW))),
        i32(floor(in.uv.y * f32(activeH))),
      ),
      vec2<i32>(0),
      maxCoord,
    );
    hdr = max(vec3<f32>(0.0), textureLoad(srcTex, px, 0).rgb);
  }

  // Exposure
  hdr = hdr * max(0.05, params.exposure);

  // ACES Filmic tone mapping
  var ldr = acesFilmic(hdr);

  // Subtle dark-room medical studio vignette
  let d = in.uv - vec2<f32>(0.5, 0.5);
  let vignette = clamp(1.0 - 0.22 * dot(d, d), 0.78, 1.0);
  ldr = ldr * vignette;

  // Linear -> sRGB encoding (unless swapchain is already -srgb)
  if (params.encodeSrgb == 1u) {
    ldr = linearToSrgb(ldr);
  }

  return vec4<f32>(ldr, 1.0);
}
