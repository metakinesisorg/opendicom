# Security and Privacy Policy

## Client-Side Patient Data Architecture

Kinesis DICOM is built so local medical images and Protected Health Information (PHI) never leave the user's device:

- **Local Execution:** DICOM parsing, codec decompression (HTJ2K, JPEG 2000, JPEG-LS, JPEG Lossless), WebGPU 3D path tracing, multi-planar reconstruction (MPR), and segmentation (MeshNet-18, Fast CT Mask, TotalSegmentator 3mm, seeded lesion isolation) run strictly in the browser.
- **No Telemetry or External Font CDNs:** Fonts are self-hosted via `@fontsource`, and no analytics or third-party tracking scripts are loaded.
- **PHI-Safe Share Links:** `··· -> Copy share link` encodes only non-identifying viewer state (public showcase ID, preset, cutaway mode, render mode, layout, camera orbit, semantic query, and `phi=0`) in the URL hash. Local filenames, `PatientName`, and `PatientID` are never serialized into URLs.
- **Hide Patient ID Mode:** Use `··· -> Hide patient ID` (or `#phi=0` in the URL) to mask patient names on screen during teaching, screenshots, or tumor boards.
- **Strict External URL Validation:** `?zip=` and `?dicomweb=` query parameters accept only `https://` (or `localhost` / `127.0.0.1` for local development) and reject `javascript:`, `data:`, and `file:` schemes.

## Clinical Disclaimer

Kinesis DICOM is provided for **research, educational, and software engineering use only**. It is **not** FDA-cleared, CE-marked, or certified as a medical device and must not be used for primary clinical diagnosis or treatment decisions.

## Reporting a Vulnerability

If you discover a security issue (such as XSS, unsafe DICOM header parsing, or unintended network egress), please report it privately to `contact@metakinesis.org` with reproduction steps rather than opening a public issue.
