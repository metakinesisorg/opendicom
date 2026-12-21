# Third-Party Notices and Data Attributions

Kinesis DICOM is released under the GNU Affero General Public License v3.0 (`LICENSE`). It bundles or fetches the following open-source libraries, AI model weights, and open-access clinical DICOM collections under their respective licenses.

## Client-Side AI Models

1. **TotalSegmentator v2 (3mm Fast 117-Organ CT Model)**
   - License: Apache License 2.0
   - Citation: Wasserthal, J., Breit, H.-C., Meyer, M. T., Pradella, M., Hinck, D., Sauter, A. W., Heye, T., Boll, D., Cyriac, J., Yang, S., Bach, M., & Segeroth, M. (2023). *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images*. Radiology: Artificial Intelligence. https://doi.org/10.1148/ryai.230024
   - Distribution: Fetched out-of-band via `pnpm run fetch-assets` (`public/models/totalseg_3mm_webgpu.onnx`).

2. **MeshNet-18 (18-Class 3D T1 Brain Parcellation)**
   - License: MIT License (Brainchop / MeshNet)
   - Citation: Fedorov, A., Damaraju, E., Calhoun, V., & Plis, S. (2017). *Almost Instant Brain Atlas Segmentation for Large-Scale Studies*. arXiv:1711.00457; Masoud, M., et al. (2023). *Brainchop: In-Browser MRI Volumetric Segmentation*.
   - Distribution: Tracked lightweight safetensors weights (`public/models/meshnet18.safetensors`, 332 KB).

3. **SlimSAM-77 Uniform (Quantized Interactive Lesion Segmentation)**
   - License: Apache License 2.0
   - Citation: Chen, Z., Fang, G., Ma, X., & Wang, X. (2023). *0.1% Data Makes Segment Anything Slim*. arXiv:2312.05284 (ONNX quantization via Xenova/slimsam-77-uniform).
   - Distribution: Fetched out-of-band via `pnpm run fetch-assets` (`public/models/slimsam_encoder_q8.onnx` 8.5 MB, `public/models/slimsam_decoder_q8.onnx` 4.7 MB).

## Open-Access Clinical DICOM Datasets (Fetched via `pnpm run fetch-assets` or Live DICOMweb)

1. **NSCLC-Radiomics (`LUNG1-048`, `LUNG1-001`)**
   - License: Creative Commons Attribution 3.0 Unported (CC BY 3.0)
   - Source: The Cancer Imaging Archive (TCIA) / NCI Imaging Data Commons (IDC)
   - Citation: Aerts, H. J. W. L., Wee, L., Rios Velazquez, E., Leijenaar, R. T. H., Parmar, C., Grossmann, P., Carvalho, S., Bussink, J., Monshouwer, R., Haibe-Kains, B., Rietveld, D., Hoebers, F., Rietbergen, M. M., Leemans, C. R., Dekker, A., Quackenbush, J., Gillies, R. J., & Lambin, P. (2019). *Data From NSCLC-Radiomics*. TCIA. https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI

2. **UPENN-GBM (`UPENN-GBM-00009`)**
   - License: Creative Commons Attribution 4.0 International (CC BY 4.0)
   - Source: The Cancer Imaging Archive (TCIA)
   - Citation: Bakas, S., Sako, C., Akbari, H., Bilello, M., Sotiras, A., Shukla, G., Rudie, J. D., Flores Santamaria, N., Fathi Kazerooni, A., Pati, S., Rathore, S., Mamourian, E., Ha, S. M., Parker, W., Doshi, J., Baid, U., Bergman, M., Binder, Z. A., Verma, R., Lustig, R. A., Desai, A. S., Bagley, S. J., Mourelatos, Z., Morrissette, J., Watt, C. D., Brem, S., Wolf, R. L., Melhem, E. R., Nasrallah, M. P., Mohan, S., O'Rourke, D. M., & Davatzikos, C. (2021). *Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients from the University of Pennsylvania Health System (UPENN-GBM)*. TCIA. https://doi.org/10.7937/TCIA.709X-DN49

3. **Yale-Brain-Mets-Longitudinal (`YG_2AYR5TVNJSOE` 2019-12-20 & 2020-07-25)**
   - License: Creative Commons Attribution 4.0 International (CC BY 4.0)
   - Source: The Cancer Imaging Archive (TCIA)
   - Citation: Chadha, S., Weiss, D., Janas, A., Ramakrishnan, D., Hager, T., et al. (2025). *Yale longitudinal dataset of brain metastases on MRI with associated clinical data (Yale-Brain-Mets-Longitudinal)* [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/3YAT-E768

4. **FDG-PET-CT-Lesions / autoPET (`PETCT_b899150306`)**
   - License: Creative Commons Attribution 4.0 International (CC BY 4.0)
   - Source: The Cancer Imaging Archive (TCIA)
   - Citation: Gatidis, S., & Kuestner, T. (2022). *A whole-body FDG-PET/CT dataset with manually annotated tumor lesions (FDG-PET-CT-Lesions)*. TCIA. https://doi.org/10.7937/GKR0-XV29

5. **CPTAC-CM (`C3L-05554`) & Vestibular-Schwannoma-MC-RC (`VS-MC-RC-043`, `VS-MC-RC-044`)**
   - License: Creative Commons Attribution 4.0 International (CC BY 4.0)
   - Source: NCI Imaging Data Commons (IDC) / TCIA.

6. **TCGA-HNSC (`TCGA-CV-5973`) & Anti-PD-1_Lung (`PD-1-Lung-00033`)**
   - License: Creative Commons Attribution 3.0 / 4.0 via NCI Imaging Data Commons (IDC) live DICOMweb.

## Core Runtime Dependencies

- `dicom-parser` (MIT)
- `fflate` (MIT)
- `onnxruntime-web` (MIT)
- `@cornerstonejs/codec-openjph`, `@cornerstonejs/codec-openjpeg`, `@cornerstonejs/codec-charls`, `@cornerstonejs/codec-libjpeg-turbo-8bit`, `@cornerstonejs/jpeg-lossless-decoder-js` (MIT / BSD)
- `@fontsource/inter`, `@fontsource/ibm-plex-mono` (SIL Open Font License 1.1)
