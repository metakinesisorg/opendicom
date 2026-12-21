# Kinesis DICOM

Browser-based WebGPU 3D volumetric DICOM viewer, linked 3-axis MPR workstation, and local segmentation suite. Runs entirely on the client with no server-side image upload.

Live demo: [metakinesis.org/dicom](https://metakinesis.org/dicom)

> **Research Use Only:** Kinesis DICOM is open-source research and educational software. It is not FDA-cleared or CE-marked as a medical device and must not be used for primary clinical diagnosis.

## Features

### WebGPU Volumetric Rendering
- Sparse `32^3` (padded to `34^3` with ghost borders) bricked `r16float` 3D texture atlas with `8^3` mask-aware sub-macrocells.
- Exact 3-pass GPU Chebyshev ($L_\infty$) empty-space skipping, residual ratio tracking volumetric shadows, and `64^3` 3D shadow + ambient occlusion cache.
- Compile-time WGSL `override` pipeline specialization across Path Tracing, pre-integrated DVR, MIP, PET fusion, SEG overlays, cutaways, and tissue spectra.
- Tricubic B-spline gradients, GGX microfacet BRDF + dual-lobe biological phase function, spatiotemporal blue noise, and albedo-demodulated SVGF denoising (`shader-f16` on supported GPUs, automatic `f32` fallback).
- GPU-smoothed 3D occupancy surfaces (`segSmooth.wgsl`) for organic, non-blocky 3D tumor/organ rendering and anti-aliased 2D MPR contours.
- Interactive `Full`, `Half`, `Quad`, and `Slab` cutaways with clinical Window/Level cross-section shading.

### Local DICOM Ingestion & Clinical Measurements
- Load local `.dcm` folders, `.zip` archives, or stream public studies via DICOMweb (`WADO-RS`).
- WASM codecs for uncompressed, HTJ2K, JPEG 2000, JPEG-LS, JPEG Lossless, and JPEG Baseline.
- Native multi-frame binary and fractional `DICOM-SEG` parser with CIELab display colors and lesion overlap priority.
- QIBA-aligned 18F-FDG PET `SUVbw` / `SUVlbm` calibration with adjustable patient weight and injected dose.
- Edge-preserving cubic Z-interpolation for thick-slice (`3-5 mm`) CT scans.
- 1-click seeded 3D lesion isolation (`<60 ms` edge-preserving CT/MRI region-grow or 41% local SUVmax PERCIST) with true axial convex-hull **RECIST 1.1** longest and perpendicular short-axis calipers, calibrated physical `mm` scale bars, and per-segment volumetrics (`mL`, `mm`, `HU`, `SUVmax`, `TLG`).

### Client-Side Segmentation & Opt-In AI Scout
- **SlimSAM-77 (`13.15 MB` Quantized ONNX):** Local foundation-model 1-click lesion segmentation on any CT, MRI, or PET slice with 3D propagation and Axial RECIST 1.1 calipers (cached locally via Cache API).
- **MeshNet-18 (`shader-f16` WebGPU):** 18-structure 3D T1 brain parcellation in ~1.4-2.5 s locally (`332 KB` weights tracked in Git).
- **TotalSegmentator v2 3mm (WebGPU ONNX):** 117-organ CT segmentation cached locally in the Cache API.
- **Fast CT Mask:** Heuristic 7-compartment CT anatomy mask with table stripping.
- **Lazy 3D Hessian & Tissue Wand:** Multiscale Frangi vesselness, sheetness, blobness, and 8-D prototype matching allocated only on first use.
- **Opt-In BYOK AI Slice Scout (`Analysis -> AI Slice Scout`):** Off by default. Connects to **Local Ollama** (`medgemma`, `llama3.2-vision`, 100% offline), **LM Studio**, or a user's own **NVIDIA NIM** token (`integrate.api.nvidia.com`) using an anonymized 16-slice axial contact sheet to jump straight to candidate lesions and trigger 3D isolation.

### Offline Desktop App & Personal Records
- **Installable Offline PWA:** Click `··· -> Install offline app` (or browser Install / Add to Dock) to cache the app shell, WASM codecs, and MeshNet-18 weights for airplane-mode use.
- **Native Desktop App (Tauri v2):** `src-tauri/` + `.github/workflows/release-desktop.yml` builds lightweight (`~10 MB`) macOS `.dmg`, Windows `.msi`/`.exe`, and Linux `.AppImage` binaries with a native CORS-free relay for local Ollama and NVIDIA NIM endpoints.
- **Portable Offline Folder:** Run `pnpm run build:portable` to generate a self-contained `release/kinesis-dicom-portable/` folder (double-click launcher for macOS/Windows/Linux) to store alongside personal DICOM CDs or encrypted medical records.

### Lightweight Footprint & Privacy
- ~`115 KB` gzip initial load (HTML + CSS + full WebGPU path tracer + MPR + RECIST; self-hosted Latin fonts, build-time minified WGSL, lazy-loaded codecs and AI modules).
- Adaptive mobile profile (`256^3` atlas cap, `40^3` shadow cache, dynamic resolution scaling, `document.hidden` pause).
- **Hide patient ID**, **Export 3D PNG**, and **PHI-free share links** (`#case=...&preset=...&cut=...&cam=...`) plus `?zip=<https-url>` and `?dicomweb=<url>&study=<uid>`.

## Architecture

```mermaid
flowchart LR
  A[Local DICOM / ZIP / DICOMweb] --> B[Parser + WASM Codecs + DICOM-SEG + PET SUV]
  B --> C[Bricked 3D Atlas + Macrocells + Chebyshev Skip]
  C --> D[Specialized WebGPU Path Tracer + Shadow Cache + f16 SVGF]
  C --> E[3-Plane Linked MPR + RECIST 1.1 Calipers]
  B --> F[Local AI: MeshNet-18 / TotalSeg 3mm / Seeded Lesion]
  F --> C
  F --> G[Volumetrics: mL / RECIST mm / HU / SUV]
```

## Quickstart

Requires **Node.js >= 20** and **pnpm 10+**.

```bash
git clone https://github.com/metakinesisorg/opendicom.git
cd opendicom
pnpm install

# Download optional large AI weights (TotalSegmentator 3mm ONNX) & CC-BY sample DICOMs
pnpm run fetch-assets

# Start local dev server (http://127.0.0.1:5173)
pnpm run dev
```

By default, the viewer boots into the `UPENN-GBM` 1 mm brain MRI when sample assets are present, and falls back to a local synthetic phantom when running without `fetch-assets`. Drag-and-drop local DICOM folders/ZIPs, MeshNet-18 brain MRI segmentation, and public NCI IDC DICOMweb studies work out of the box.

### Sample Clinical Cases (`pnpm run fetch-assets`)

| Case ID | Dataset & License | Modalities | Contents |
| --- | --- | --- | --- |
| `nsclc-lung-tumor` | TCIA NSCLC-Radiomics `LUNG1-048` (CC BY 3.0) | CT + `DICOM-SEG` | 135 CT slices + expert `GTV-1` primary lung neoplasm, lungs, spinal cord |
| `upenn-gbm` | TCIA UPENN-GBM `UPENN-GBM-00009` (CC BY 4.0) | T1-Gd MRI | 192 isotropic 1 mm post-gadolinium glioblastoma MRI slices |
| `yale-mets-baseline` | TCIA Yale-Brain-Mets-Longitudinal `YG_2AYR5TVNJSOE` (CC BY 4.0) | T1-Gd MRI | 208 isotropic 0.9 mm post-gadolinium brain metastasis baseline (2019-12-20) |
| `yale-mets-followup` | TCIA Yale-Brain-Mets-Longitudinal `YG_2AYR5TVNJSOE` (CC BY 4.0) | T1-Gd MRI | 208 isotropic 0.9 mm 7-month longitudinal follow-up showing lesion response (2020-07-25) |
| `fdg-petct-tumor` | TCIA autoPET `PETCT_b899150306` (CC BY 4.0) | CT + 18F-FDG PET + `DICOM-SEG` | 290 CT + 242 calibrated SUVbw PET slices + manual FDG tumor mask |
| `mri-head-t1-mprage` | NCI IDC `VS-MC-RC-044` (CC BY 4.0) | T1-Gd MRI | 176 isotropic 1 mm vestibular schwannoma slices |
| `ct-whole-head-1mm` | NCI IDC `CPTAC-CM C3L-05554` (CC BY 4.0) | 1.0 mm CE CT | 219-slice contrast cranial CT |

## Configuration & Self-Hosting

Optional build-time environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_BRAND_NAME` | `Kinesis` | Display name |
| `VITE_ASSET_BASE_URL` | *(relative)* | Custom base URL serving `models/` and `samples/` |
| `VITE_DEFAULT_DICOMWEB_URL` | `https://d14fa38qiwhyfd.cloudfront.net/dicomweb` | Default DICOMweb WADO-RS endpoint |

For multi-threaded ONNX Runtime WebGPU execution, serve with cross-origin isolation headers:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: credentialless
```

## Browser Support

| Browser | Status |
| --- | --- |
| Chrome / Edge 113+ (macOS, Windows, Linux, Android) | Full WebGPU path tracing + local AI |
| Safari 18+ (macOS Sequoia, iOS 18+) | Full WebGPU support |
| Non-WebGPU browsers | Displays WebGPU compatibility guidance |

## Development & Tests

```bash
pnpm run typecheck
pnpm test
pnpm run build
```

## License & Attributions

Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE). Commercial closed-source licensing is available from Metakinesis (`contact@metakinesis.org`) to support cancer research. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for AI model licenses (Apache-2.0 TotalSegmentator & SlimSAM, MIT MeshNet) and CC-BY clinical dataset citations.
