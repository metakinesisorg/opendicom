# Contributing to Kinesis DICOM

Contributions are welcome across WebGPU rendering, DICOM/DICOM-SEG ingestion, client-side medical AI, clinical UX, and automated testing.

## Local Development

```bash
pnpm install
pnpm run fetch-assets   # downloads large ONNX weights & CC-BY clinical tumor DICOMs
pnpm run dev            # opens http://127.0.0.1:5173
```

To verify existing assets against `public/manifest.json` SHA-256 checksums:

```bash
pnpm run fetch-assets -- --verify
```

## Quality Checks

Run all checks before opening a pull request:

```bash
pnpm run typecheck
pnpm test
pnpm run build
```

## WebGPU / WGSL Guidelines

- **Resource Limits:** Keep total sampled textures per pipeline strictly at or below 16 (`maxSampledTexturesPerShaderStage = 16`).
- **WGSL Tint Strictness:**
  - Never name WGSL variables or struct fields `active` (reserved in several Tint versions).
  - Always parenthesize comparison expressions inside `select((a < b), (c > d), cond)`.
- **Local-First Privacy:** Do not add external font CDNs, analytics, or backend upload calls. Never serialize local filenames or DICOM PHI into share URLs.
- **No Large Binaries in Git:** Do not commit `.zip` archives or large `.onnx` models; register them in `public/manifest.json` instead.
