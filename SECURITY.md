# Security and Privacy Policy

## Zero-Cloud Patient Data Architecture

Kinesis DICOM is designed so that local medical images and Protected Health Information (PHI) never leave the user's device:

- **100% Client-Side Execution:** All DICOM parsing, codec decompression (HTJ2K, JPEG 2000, JPEG-LS, JPEG Lossless), WebGPU 3D path tracing, multi-planar reconstruction (MPR), and AI segmentation (MeshNet-18, Fast CT Anatomy, TotalSegmentator 3mm) run strictly inside the browser.
- **No Telemetry or External Font Calls:** UI fonts are self-hosted via `@fontsource`, and no analytics or third-party tracking scripts are loaded.
- **PHI-Safe Shareable Links:** Clicking **Share** encodes only non-identifying viewer parameters (public showcase ID, transfer function preset, cutaway mode, render mode, layout, camera orbit, semantic query, and `phi=0` anonymization toggle) in the URL hash. Local filenames, `PatientName`, and `PatientID` are never serialized into URLs.
- **Hide PHI Mode:** Use the **Hide PHI** button in the topbar (or `#phi=0` in the URL) to mask patient names on screen during teaching, screenshots, or tumor board presentations.
- **Strict External URL Validation:** `?zip=` and `?dicomweb=` query parameters only accept `https://` (or `localhost` / `127.0.0.1` for local development) and reject `javascript:`, `data:`, and `file:` schemes.

## Clinical Disclaimer

Kinesis DICOM is provided for **research, educational, and software engineering use only**. It is **not** FDA-cleared, CE-marked, or certified as a medical device and must not be used for primary clinical diagnosis or treatment decisions.

## Reporting a Vulnerability

If you discover a security issue (such as XSS, unsafe DICOM header parsing, or unintended external network egress), please report it privately to `contact@metakinesis.org` with reproduction steps rather than opening a public issue.
