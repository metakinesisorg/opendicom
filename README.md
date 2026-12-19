# Kinesis DICOM

**Zero-cloud, WebGPU-native 3D volumetric DICOM path tracer, multi-planar oncology workstation, and client-side medical AI platform.**

Live demo: **[metakinesis.org/dicom](https://metakinesis.org/dicom)**

> **Research Use Only:** Kinesis DICOM is open-source research and educational software. It is not FDA-cleared or CE-marked as a medical device and must not be used for primary clinical diagnosis.

---

## Highlights

- **Cinematic WebGPU Volumetric Path Tracer**
  - Bricked out-of-core 3D volume atlas with mask-aware `8^3` sub-macrocell skipping and Residual Ratio Tracking volumetric shadows.
  - Tricubic B-spline smooth gradients, Heitz GGX VNDF specular shading, dual-lobe biological phase function, chromatic subsurface scattering, 64^3 3D shadow + ambient occlusion cache, exact 1D prefix-sum pre-integrated DVR, spatiotemporal blue noise, and albedo-demodulated SVGF denoising.
  - Real-time surgical cutaways (`Full`, `Half`, `Quad`, `Slab`) with diagnostic MPR shading on cut planes.
- **Full Clinical DICOM Ingestion (100% Local)**
  - Drag-and-drop folders, local `.dcm` / `.zip` archives, or stream public studies via DICOMweb (`WADO-RS`).
  - Hardware-independent WASM decoding for uncompressed, HTJ2K, JPEG 2000, JPEG-LS, JPEG Lossless, and JPEG Baseline.
  - Native multi-frame binary/fractional **`DICOM-SEG`** parser with CIELab display color decoding and lesion overlap priority (tumors are never overwritten by enclosing organ masks).
  - QIBA-compliant **18F-FDG PET SUVbw / SUVlbm** calibration with live patient weight & injected dose adjustment.
  - Automatic edge-preserving cubic thick-slice Z-refinement (2x through-plane upsampling for 3-5 mm hospital scans with zero Gibbs overshoot).
- **5-Layer Learned Tissue Spectra & In-Browser AI**
  - **MeshNet-18 (`shader-f16` WebGPU):** 18-class 3D T1 brain parcellation in ~1.4-2.5s locally.
  - **TotalSegmentator 3mm (WebGPU ONNX):** 117-organ CT segmentation cached in browser Cache API.
  - **Fast CT Smart Mask:** Instant 7-compartment CT anatomy + CT couch table stripping.
  - **3D Hessian Multiscale Vesselness / Sheetness / Blobness** (`Frangi` eigenvalue filter) and **8-D Zero-Shot Tissue Wand** (positive include + Alt/Shift negative exclude).
  - **Zero-Cloud Semantic Optical Compiler:** Natural-language visual isolation (`"isolate tumor"`, `"glass skull + vessels"`, `"peel to brain cortex"`).
  - **Clinical Quantitative Volumetrics:** Instant per-segment Volume (mL), Max Axis (mm), Equivalent Diameter (mm), Mean HU, PET `SUVmax`, `SUVmean`, and `TLG`.
- **Mobile & Thermal-Aware Performance Engine**
  - Automatically scales atlas resolution (`256^3`), shadow cache (`40^3`), `176^3` mobile MeshNet-18, dynamic resolution scaling (DRS), idle `48 spp` thermal stop, and `document.hidden` 0% GPU sleep for phones and tablets.
- **Privacy & Safe Sharing**
  - Zero external network requests at boot (self-hosted fonts via `@fontsource`).
  - **Hide PHI** one-click screen anonymization, **PNG Snapshot** capture, and **PHI-Free Share Links** (`#case=...&preset=...&cut=...&cam=...`) plus `?zip=<https-url>` / `?dicomweb=<url>&study=<uid>` support.

---

## Architecture

```mermaid
flowchart LR
  A[Local DICOM / ZIP / DICOMweb] --> B[Parser + WASM Codecs + DICOM-SEG + PET SUV]
  B --> C[Bricked 3D Atlas + Macrocells + Hessian]
  C --> D[WebGPU Path Tracer + 3D Shadow Cache + SVGF]
  C --> E[3-Plane Linked MPR Renderer]
  B --> F[Client-Side AI: MeshNet-18 / TotalSeg 3mm / CT Mask]
  F --> C
  F --> G[Quantitative Volumetrics mL / mm / HU / SUV]
```

---

## Quickstart

Requires **Node.js >= 20** and **pnpm 10+**.

```bash
git clone https://github.com/metakinesis/kinesis-dicom.git
cd kinesis-dicom
pnpm install

# Fetch large AI weights (TotalSegmentator 3mm ONNX) & CC-BY clinical tumor DICOMs
pnpm run fetch-assets

# Start local dev server (http://127.0.0.1:5173)
pnpm run dev
```

Even without running `fetch-assets`, the app boots immediately into an instant synthetic Thoracic Oncology PET-CT + SEG phantom, supports dropping any local DICOM folder/ZIP, runs MeshNet-18 brain MRI segmentation (`332 KB`, included in Git), and connects to live public NCI IDC DICOMweb studies.

### Included Clinical Tumor Showcase Cases (via `pnpm run fetch-assets`)

| Case ID | Dataset & License | Modalities | Highlights |
| --- | --- | --- | --- |
| `nsclc-lung-tumor` | TCIA NSCLC-Radiomics `LUNG1-048` (CC BY 3.0) | CT + `DICOM-SEG` | 135 CT slices + expert `GTV-1` primary lung neoplasm, left/right lungs, spinal cord |
| `upenn-gbm` | TCIA UPENN-GBM `UPENN-GBM-00009` (CC BY 4.0) | T1-Gd MRI | 192 isotropic 1 mm stealth-post glioblastoma brain tumor slices |
| `fdg-petct-tumor` | TCIA autoPET `PETCT_2ad62beb52` (CC BY 4.0) | CT + 18F-FDG PET | 240 CT + 200 calibrated SUVbw PET slices with hypermetabolic tumor uptake |
| `mri-head-t1-mprage` | NCI IDC `VS-MC-RC-044` (CC BY 4.0) | T1-Gd MRI | 176 isotropic 1 mm Vestibular Schwannoma brain tumor slices |
| `ct-whole-head-1mm` | NCI IDC `CPTAC-CM C3L-05554` (CC BY 4.0) | 1.0 mm CE CT | 219-slice high-resolution contrast cranial CT |

---

## Self-Hosting & Configuration

Optional build-time environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_BRAND_NAME` | `Kinesis` | Display name for branding |
| `VITE_ASSET_BASE_URL` | *(relative)* | Custom CDN / S3 base URL serving `models/` and `samples/` |
| `VITE_DEFAULT_DICOMWEB_URL` | `https://d14fa38qiwhyfd.cloudfront.net/dicomweb` | Default DICOMweb WADO-RS server |

For full multi-threaded ONNX Runtime WebGPU performance, serve with cross-origin isolation headers:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: credentialless
```

## Browser Compatibility

| Browser | Status |
| --- | --- |
| Chrome / Edge 113+ (macOS, Windows, Linux, Android) | Full WebGPU path tracing + AI |
| Safari 18+ (macOS Sequoia, iOS 18+) | Full WebGPU support |
| Non-WebGPU browsers | Displays interactive WebGPU compatibility guidance card |

---

## Testing & Verification

```bash
pnpm run typecheck
pnpm test
pnpm run build
```

## License & Attributions

Code is licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for AI model licenses (Apache-2.0 TotalSegmentator, MIT MeshNet) and CC-BY clinical dataset citations.
