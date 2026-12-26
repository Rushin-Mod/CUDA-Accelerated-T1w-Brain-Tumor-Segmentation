# CUDA-Accelerated T1w Brain Tumor Segmentation

![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B-76B900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Medical%20Imaging%20(T1w%20MRI)-0A66C2)
![Pipeline](https://img.shields.io/badge/Pipeline-v5-success)

An automated, GPU-accelerated medical image processing pipeline for segmenting brain tumors from 3D T1-weighted (T1w) MRI volumes. This system pairs deterministic anatomical preprocessing in Python with high-throughput CUDA C++ kernels (`v5`) to perform intensity-based and morphological tumor isolation, volumetric estimation, and cohort-level visual verification.

## Table of Contents

* [Key Capabilities](#key-capabilities)
* [Cohort Evaluation Results (`v5`)](#cohort-evaluation-results-v5)
* [System Architecture](#system-architecture)
* [Repository Layout](#repository-layout)
* [Installation & Execution](#installation--execution)
* [Evaluation Metrics & Limitations](#evaluation-metrics--limitations)

## Key Capabilities

* **Canonical Spatial Alignment:** Standardizes volumetric orientation and coordinate framing across heterogeneous T1w MRI scans prior to intensity analysis (`align_canonical.py`).
* **CUDA-Optimized Processing (`v5`):** Offloads compute-intensive voxel operations, baseline healthy-tissue estimation, and iterative morphological refinement to NVIDIA GPUs (`detect_tumor_cuda_v5.cu`).
* **Quantitative Volumetric Auditing:** Evaluates predicted tumor masks against ground-truth annotations using volumetric comparison ($\text{mL}$), accuracy metrics (`Acc`), and relative volume error (`Err`) (`verify_py.py`).
* **Automated Cohort Visualization:** Generates publication-ready multi-panel axial slice overlays comparing predicted contours, ground-truth boundaries, and bounding regions across the entire evaluation cohort (`visualize_results.py`).

## Cohort Evaluation Results (`v5`)

The figures below illustrate segmentation performance across subjects `RS001` through `RS048` using the `v5` CUDA pipeline. Each axial slice displays:

* **Cyan Dashed Bounding Box:** Localized region of interest (ROI) search window.
* **Filled Amber / Green Contours:** Predicted tumor segmentation versus ground-truth boundary.
* **Header Telemetry:** Subject ID, Observed Volume (`Obs`), Actual Ground-Truth Volume (`Act`), Segmentation Accuracy (`Acc`), and Relative Volume Error (`Err`).

> **Note:** Ensure `cohort_montage_v5_page1.jpg` and `cohort_montage_v5_page2.jpg` are saved inside an `assets/` folder at the repository root (or update the image paths below accordingly).

### Cohort Overview — Page 1/2 (`RS001` – `RS022`)
![T1w Brain Tumor Segmentation Cohort Overview (v5, Page 1/2)](assets/cohort_montage_v5_page1.png)

### Cohort Overview — Page 2/2 (`RS023` – `RS048`)
![T1w Brain Tumor Segmentation Cohort Overview (v5, Page 2/2)](assets/cohort_montage_v5_page2.png)

## System Architecture

The end-to-end workflow is decoupled into five modular stages:

```text
  [Raw T1w MRI Volumes]
           │
           ▼
  1. Spatial Alignment       ──► code/src/align_canonical.py
           │
           ▼
  2. Volume Preprocessing    ──► code/src/preprocess_export.py
           │
           ▼
  3. CUDA Segmentation (v5)  ──► code/src/detect_tumor_cuda_v5.cu
           │                     (supported by calculate_baseline.cu & kernel*.cu)
           ▼
  4. Metric Verification     ──► code/src/verify_py.py
           │
           ▼
  5. Cohort Visualization    ──► code/src/visualize_results.py
```

| Stage | Module(s) | Technical Responsibility |
| :--- | :--- | :--- |
| **1. Alignment** | `align_canonical.py` | Reorients 3D NIfTI volumes to canonical anatomical axes (RAS) and normalizes spatial metadata. |
| **2. Preprocessing** | `preprocess_export.py` | Applies skull/background masking, intensity normalization, and exports contiguous binary buffers for GPU transfer. |
| **3. GPU Segmentation** | `detect_tumor_cuda_v5.cu`<br>`calculate_baseline.cu`<br>`kernel*.cu` | Computes contralateral/healthy baseline intensity statistics and executes multi-pass CUDA segmentation kernels. |
| **4. Verification** | `verify_py.py` | Computes predicted vs. ground-truth volumes ($\text{mL}$), overlap accuracy (`Acc`), and volumetric error (`Err`). |
| **5. Visualization** | `visualize_results.py` | Extracts representative axial slices and compiles multi-page cohort overview montages. |

## Repository Layout

```text
.
├── assets/
│   ├── cohort_montage_v5_page1.jpg     # Cohort evaluation montage (RS001–RS022)
│   └── cohort_montage_v5_page2.jpg     # Cohort evaluation montage (RS023–RS048)
└── code/
    └── src/
        ├── align_canonical.py          # Canonical orientation & spatial alignment
        ├── preprocess_export.py        # Volume preprocessing & CUDA-ready binary export
        ├── calculate_baseline.cu       # Baseline intensity/region statistics in CUDA
        ├── kernel.cu                   # Initial CUDA processing kernel
        ├── kernel2.cu                  # Second-stage CUDA processing kernel
        ├── kernel3.cu                  # Third-stage CUDA processing kernel
        ├── detect_tumor.cu             # Earlier CUDA tumor segmentation pipeline
        ├── detect_tumor_cuda_v5.cu     # Primary CUDA tumor segmentation pipeline (v5)
        ├── verify_py.py                # Python validation against ground-truth masks
        ├── visualize_results.py        # Slice overlay & cohort montage generation
        ├── main.ipynb                  # Interactive experimentation & debugging notebook
        └── README.md                   # Source-level implementation notes
```

## Installation & Execution

### Prerequisites

* **Hardware:** NVIDIA GPU (Compute Capability $\ge 6.0$)
* **CUDA Toolkit:** `nvcc` (CUDA 11.0 or newer recommended)
* **Python:** `3.8+` with `numpy`, `nibabel`, `scipy`, `matplotlib`, and `opencv-python`

### Quick Start

1. **Install Python dependencies:**
   ```bash
   pip install numpy nibabel scipy matplotlib opencv-python
   ```

2. **Align and preprocess input T1w MRI volumes:**
   ```bash
   python code/src/align_canonical.py
   python code/src/preprocess_export.py
   ```

3. **Compile and run the `v5` CUDA segmentation binary:**
   ```bash
   nvcc -O3 code/src/detect_tumor_cuda_v5.cu -o detect_tumor_v5
   ./detect_tumor_v5
   ```

4. **Run quantitative verification and render cohort montages:**
   ```bash
   python code/src/verify_py.py
   python code/src/visualize_results.py
   ```
## Desktop App

[HemiSight](https://github.com/Rushin-Mod/HemiSight) is a Windows desktop app built on this pipeline. It adds a guided workflow, a 3D viewer and PDF reports. Try the [live demo](https://hemisight.pages.dev/).

## Evaluation Metrics & Limitations

### Telemetry Definitions

* **Observed Volume ($\text{Obs}$):** Total segmented tumor volume calculated from voxel count and voxel spacing ($\text{mL}$).
* **Actual Volume ($\text{Act}$):** Ground-truth annotated tumor volume ($\text{mL}$). Cases lacking ground truth are marked `N/A` (e.g., `RS048`).
* **Relative Volume Error ($\text{Err}$):** Percentage deviation between predicted and ground-truth volumes:
  $$\text{Err} = \frac{|\text{Obs} - \text{Act}|}{\text{Act}} \times 100\%$$
* **Segmentation Accuracy ($\text{Acc}$):** Voxel-wise overlap score against ground truth across the candidate region.

### Known Edge Cases

* **Hemispheric ROI Localization:** In rare cases where bilateral symmetry assumptions are disrupted by severe midline shift or artifacting (e.g., `RS001`, `RS027`, `RS043`), the candidate ROI bounding box may localize to the contralateral hemisphere.
* **Small / Low-Contrast Lesions:** Sub-$2\text{ mL}$ lesions with subtle T1w hypointensity (e.g., `RS005`) can exhibit elevated relative volume error due to boundary thresholding sensitivity.
