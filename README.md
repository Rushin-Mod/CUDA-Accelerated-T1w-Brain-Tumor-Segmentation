# GPU-Accelerated Tumor Detection & Digital Image Processing

A high-performance, hybrid **CUDA C/C++** and **Python** digital image processing framework engineered for automated **tumor segmentation and detection**. By offloading compute-intensive pixel-level transformations, spatial filtering, and region-analysis algorithms onto NVIDIA GPUs, this pipeline achieves substantial throughput improvements over sequential CPU baselines while maintaining strict numerical parity with reference Python implementations.

---

## 📋 Table of Contents

- [Overview & Architecture](#-overview--architecture)
- [Repository Structure](#-repository-structure)
- [Core Components & Technical Details](#-core-components--technical-details)
- [CUDA Optimization Evolution](#-cuda-optimization-evolution)
- [Prerequisites & Environment Setup](#-prerequisites--environment-setup)
- [Build & Execution Workflow](#-build--execution-workflow)
- [Verification & Benchmarking](#-verification--benchmarking)
- [Documentation & Development Logs](#-documentation--development-logs)

---

## 🏗️ Overview & Architecture

Medical and diagnostic image processing requires executing multi-stage mathematical transformations across high-resolution 2D/3D spatial grids. Executing these operations sequentially introduces severe latency bottlenecks. This repository implements an end-to-end heterogeneous computing pipeline partitioned into three distinct stages:

1. **Host Preprocessing & Serialization (Python):** Normalizes raw medical scan imagery, strips metadata overhead, and serializes pixel intensities into contiguous, flat binary/tensor buffers optimized for rapid host-to-device (`H2D`) PCIe memory transfers.
2. **Device Compute Engine (CUDA C/C++):** Executes custom parallel kernels across thousands of GPU threads to perform intensity thresholding, noise suppression, edge/gradient computation, morphological refinement, and tumor region isolation.
3. **Host Validation & Visualization (Python):** Deserializes device-to-host (`D2H`) output buffers, verifies pixel-wise accuracy against single-threaded/vectorized Python reference models, and renders diagnostic overlays.

```text
┌─────────────────────────┐      Binary Buffers      ┌──────────────────────────────┐
│   Python Preprocessing  │ ───────────────────────► │     CUDA Host & Device       │
│  (preprocess_export.py) │                          │  (detect_tumor_cuda_v5.cu)   │
└─────────────────────────┘                          └──────────────┬───────────────┘
                                                                    │ Raw Masks & Timings
                                                                    ▼
┌─────────────────────────┐      Verified Masks      ┌──────────────────────────────┐
│   Visual Diagnostics    │ ◄─────────────────────── │    Numerical Verification    │
│ (visualize_results.py)  │                          │        (verify_py.py)        │
└─────────────────────────┘                          └──────────────────────────────┘
```

---

## 📁 Repository Structure

```text
DIP_2026_P20_G9/
├── code/
│   ├── src/
│   │   ├── calculate_baseline.cu      # Sequential CPU baseline & reference execution timing
│   │   ├── detect_tumor.cu            # Initial end-to-end CUDA tumor detection prototype
│   │   ├── detect_tumor_cuda_v5.cu    # Production-grade, multi-stage optimized CUDA v5 pipeline
│   │   ├── kernel.cu                  # Foundational 2D grid/block image processing kernel (v1)
│   │   ├── kernel2.cu                 # Shared-memory & tiled neighborhood convolution kernel (v2)
│   │   ├── kernel3.cu                 # Fused/specialized morphological & thresholding kernel (v3)
│   │   ├── main.ipynb                 # Interactive notebook for prototyping & visual inspection
│   │   ├── preprocess_export.py       # Image normalization & raw binary export pipeline
│   │   ├── verify_py.py               # Automated pixel-level accuracy & tolerance checker
│   │   └── visualize_results.py       # Mask overlay, bounding-box, and comparative plotting tool
│   └── placeholder.txt
├── MidSem_Evaluation/                 # Architectural design documentation & intermediate benchmarks
├── EndSem_Evaluation/                 # Comprehensive technical summary & final speedup analysis
└── Weekly_Progress_Report/            # Iterative engineering logs & kernel profiling (Week 1 – Week 9)
```

---

## ⚙️ Core Components & Technical Details

### 1. CUDA Compute Kernels (`code/src/*.cu`)
* **`calculate_baseline.cu`:** Establishes the deterministic single-threaded execution baseline. It processes the serialized image buffers on the host CPU and records wall-clock execution times (`std::chrono` / CUDA events) to serve as the denominator for all GPU speedup metrics.
* **`kernel.cu`, `kernel2.cu`, & `kernel3.cu`:** Modular kernel files isolating specific digital image processing primitives—such as 2D spatial filtering, histogram/intensity thresholding, and morphological erosion/dilation—allowing targeted profiling of memory bandwidth and warp occupancy.
* **`detect_tumor.cu`:** Integrates the foundational kernels into a complete host-device pipeline, handling `cudaMalloc`, `cudaMemcpy`, grid/block dimensioning, and device synchronization.
* **`detect_tumor_cuda_v5.cu`:** The flagship, heavily refactored CUDA implementation (`74 KB`). It consolidates multi-pass processing stages, minimizes host-device synchronization stalls, and incorporates advanced GPU memory and execution optimizations for maximum throughput.

### 2. Python Data & Validation Pipeline (`code/src/*.py`)
* **`preprocess_export.py`:** Reads raw input imagery, applies contrast/intensity normalization and resizing, and exports deterministic flat binary files alongside dimension metadata headers so the C++/CUDA binaries require zero external image-decoding dependencies (such as OpenCV C++).
* **`verify_py.py`:** Computes an independent ground-truth segmentation mask in Python and compares it element-by-element against the output generated by the CUDA binaries, reporting exact match percentages, Mean Squared Error (MSE), or Dice similarity metrics.
* **`visualize_results.py`:** Generates side-by-side visual comparisons of original scans, ground-truth references, and CUDA-predicted tumor regions with contour highlights and anomaly overlays.
* **`main.ipynb`:** Provides an interactive environment for step-by-step algorithm experimentation, parameter sensitivity testing, and inline plotting.

---

## 🚀 CUDA Optimization Evolution

The codebase documents an iterative hardware-aware optimization progression across kernel versions:

* **Global Memory Coalescing:** Structuring 2D image indexing (`row * width + col`) so adjacent threads within a 32-thread warp access contiguous 128-byte cache lines, maximizing global memory bus utilization.
* **Shared Memory Tiling & Halo Cells (`kernel2.cu` & `v5`):** Caching 2D image tiles along with boundary apron (halo) pixels inside low-latency on-chip `__shared__` memory to eliminate redundant global memory reads during neighborhood stencil/convolution operations.
* **Kernel Fusion & Reduced Launch Overhead (`detect_tumor_cuda_v5.cu`):** Merging sequential element-wise transformations into unified kernels to reduce global memory round-trips and minimize CUDA API kernel launch latency.
* **Thread Coarsening & Occupancy Tuning:** Balancing registers-per-thread and shared memory allocation per block to maximize active warps per Streaming Multiprocessor (SM) while avoiding warp divergence in conditional thresholding branches.

---

## 🛠️ Prerequisites & Environment Setup

Before compiling and executing the pipeline, ensure your system meets the following requirements:

* **GPU Hardware:** NVIDIA GPU (Compute Capability 6.0+ recommended)
* **CUDA Toolkit:** NVIDIA CUDA Compiler (`nvcc` 11.0 or later) and compatible NVIDIA display driver
* **C++ Standard:** C++14 or C++17 host compiler (`g++` on Linux or MSVC on Windows)
* **Python Environment:** Python 3.8+ with the following scientific computing packages:
  ```bash
  pip install numpy opencv-python matplotlib scipy jupyter
  ```

---

## 💻 Build & Execution Workflow

### Step 1: Preprocess & Serialize Input Imagery
Navigate to the source directory and run the preprocessing script to generate the binary buffers required by the CUDA executables:
```bash
cd code/src
python preprocess_export.py
```

### Step 2: Compile the Baseline & CUDA Pipelines
Compile the CPU baseline and GPU kernels using `nvcc` with `-O3` host optimizations. Replace `-arch=sm_75` with the compute capability flag matching your target GPU (e.g., `sm_61`, `sm_75`, `sm_86`, `sm_89`):

```bash
# 1. Compile the sequential CPU baseline
nvcc -O3 calculate_baseline.cu -o calculate_baseline

# 2. Compile the initial CUDA prototype
nvcc -O3 -arch=sm_75 detect_tumor.cu -o detect_tumor

# 3. Compile the optimized v5 CUDA tumor detection pipeline
nvcc -O3 -arch=sm_75 detect_tumor_cuda_v5.cu -o detect_tumor_v5
```

### Step 3: Run Execution & Timing Benchmarks
Execute the baseline and the `v5` GPU pipeline to generate output segmentation masks and log kernel vs. end-to-end execution times:
```bash
./calculate_baseline
./detect_tumor_v5
```

### Step 4: Validate & Visualize Outputs
Verify numerical accuracy against the Python reference model and render the final visual diagnostics:
```bash
python verify_py.py
python visualize_results.py
```

### Step 5: Interactive Analysis (Optional)
Launch the Jupyter Notebook to inspect intermediate filtering stages and adjust detection thresholds interactively:
```bash
jupyter notebook main.ipynb
```

---

## 📊 Verification & Benchmarking

Performance and accuracy are evaluated across two primary dimensions:

1. **Execution Latency & Speedup ($\text{Speedup} = \frac{T_{\text{CPU}}}{T_{\text{GPU}}}$):**
   * **Kernel-Only Execution Time:** Measured using hardware-level `cudaEventRecord()` timers around kernel launches to evaluate pure compute and memory-bandwidth efficiency.
   * **End-to-End Pipeline Time:** Includes host memory allocation, `H2D` data transfer, kernel execution, and `D2H` result retrieval.
2. **Segmentation Fidelity:**
   * Cross-checked via `verify_py.py` to ensure floating-point and integer morphological operations in `detect_tumor_cuda_v5.cu` align with reference outputs without boundary artifacts or race conditions.

---

## 📚 Documentation & Development Logs

* **Iterative Engineering Logs (`Weekly_Progress_Report/Week1` – `Week9`):** Detailed technical notes documenting kernel refactoring, memory bottleneck profiling, bug fixes, and incremental performance gains.
* **Technical Presentations & Reports (`MidSem_Evaluation/` & `EndSem_Evaluation/`):** Visual breakdowns of the algorithmic pipeline, memory hierarchy diagrams, and comparative speedup charts across kernel versions.