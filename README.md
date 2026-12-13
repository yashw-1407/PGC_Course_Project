# Shape-Aware CUDA Kernel Optimization for Low-Latency MobileNetV2 Inference

> **Can choosing a different CUDA kernel for each layer shape beat using one fused kernel everywhere?**  
> Yes — on an **NVIDIA RTX 4050 Laptop GPU**, combining **BatchNorm folding**, **custom fused & tiled CUDA kernels**, **per-shape auto-tuning**, and **CUDA Graphs** speeds up batch-1 MobileNetV2 inference by **5.56×** (from **5.22 ms** down to **0.94 ms**, or **1,038.9 images/sec**) while matching the original model's top-1 predictions on **100 / 100** test images.

---

## Table of Contents

1. [What Is This Project About? (Beginner Guide)](#-what-is-this-project-about-beginner-guide)
2. [How the Pipeline Works](#-how-the-pipeline-works)
3. [Key Results & Comparisons](#-key-results--comparisons)
   - [End-to-End Model Performance](#1-end-to-end-model-performance)
   - [Per-Shape Kernel Selection (Why One Size Doesn't Fit All)](#2-per-shape-kernel-selection-why-one-size-doesnt-fit-all)
   - [Round-by-Round Stability](#3-round-by-round-stability)
4. [Step-by-Step Experiments & Screenshots](#-step-by-step-experiments--screenshots)
5. [Quick Start: Run It Yourself](#-quick-start-run-it-yourself)
6. [Project Structure](#-project-structure)
7. [References & Evidence](#-references--evidence)

---

## 🧠 What Is This Project About? (Beginner Guide)

When you run a vision AI model like **MobileNetV2** on **one image at a time** (batch size = 1, typical for real-time cameras or robotics), the GPU spends a lot of time **launching tiny operations** and **moving data back and forth** between slow GPU memory (VRAM) and fast on-chip memory (registers / shared memory).

MobileNetV2 has **17 depthwise 3×3 convolution layers**, each followed by **Batch Normalization (BatchNorm)** and **ReLU6** activation. Instead of running them as separate, unoptimized steps, this project applies five GPU optimization techniques:

| Concept | Plain-English Explanation |
|---|---|
| **1. BatchNorm Folding** | At inference time, BatchNorm is just a fixed multiply-and-add. We mathematically merge ("fold") it into the convolution's weights and bias beforehand so the GPU skips an entire layer! |
| **2. Memory Coalescing** | GPU threads work in groups (warps). If neighboring threads read neighboring pixels in memory (row-major mapping), the GPU fetches data in one clean transaction instead of many scattered reads. |
| **3. Kernel Fusion** | Normally, `Conv2D` writes its output to VRAM, and `ReLU6` reads it right back. **Fusing** `Conv2D + Bias + ReLU6` into one CUDA kernel keeps the intermediate value in a fast register and writes to VRAM only once. |
| **4. Shared-Memory Tiling** | Neighboring 3×3 convolution windows overlap! **Tiled kernels** (`16×16` or `32×8` thread blocks) load an input patch into fast on-chip shared memory so threads can reuse overlapping pixels. |
| **5. Shape-Aware Selection + CUDA Graphs** | Early layers have large images (`112×112`) with few channels (`32`), while late layers have tiny images (`7×7`) with many channels (`960`). No single kernel wins every shape! We benchmark 4 candidates per shape, pick the fastest valid one, and wrap the whole model in a **CUDA Graph** to eliminate Python/CPU launch overhead. |

---

## ⚙️ How the Pipeline Works

```mermaid
flowchart TD
    A["100 Imagenette Images + Pretrained MobileNetV2"] --> B["Preprocess (1 × 3 × 224 × 224 FP32)"]
    B --> C["Reference Original Model (Eager & CUDA Graph)"]
    B --> D["Fold BatchNorm into 17 Depthwise Conv Layers"]
    D --> E["Group Layers into 10 Unique (H×W, Channels, Stride) Shapes"]
    E --> F["Benchmark 4 Candidates per Shape<br/>(Folded PyTorch, Direct Fused, Tile 16×16, Tile 32×8)"]
    F --> G["Validate Accuracy (atol=1e-5, rtol=1e-4) & Pick Lowest Median"]
    G --> H["Bind Winning Kernels & Capture Full-Model CUDA Graph"]
    D --> I["Uniform Controls (Folded PyTorch & Uniform Fusion Graphs)"]
    I --> H
    C --> J["Verify 100/100 Top-1 Prediction Agreement"]
    H --> J
    J --> K["7-Round Randomized Benchmark (100 requests/round)"]
```

---

## 📊 Key Results & Comparisons

All recorded benchmarks below were run on an **NVIDIA GeForce RTX 4050 Laptop GPU** (Driver `610.91`, CUDA `12.8`, Python `3.13.5`, PyTorch `2.10.0+cu128`). Raw logs are stored in [`results/20261213_202133_817155_graph_tune/`](results/20261213_202133_817155_graph_tune/).

### 1. End-to-End Model Performance

![End-to-End Latency and Throughput Comparison](docs/figures/end_to_end_comparison.png)

| Configuration | Median Latency (ms) | p95 Latency (ms) | Throughput (img/s) | Speedup vs Eager | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|
| **Original (Eager PyTorch)** | 5.2218 | 8.9203 | 172.40 | 1.00× | Reference |
| **Original (CUDA Graph)** | 1.0155 | 1.2413 | 950.27 | 5.14× | 100 / 100 |
| **Folded BN (CUDA Graph)** | 0.9980 | 1.1781 | 977.30 | 5.23× | 100 / 100 |
| **Uniform Fusion (CUDA Graph)** | 0.9561 | **1.0676** | 1,029.37 | 5.46× | 100 / 100 |
| **Shape-Aware (CUDA Graph)** | **0.9390** | 1.1058 | **1,038.88** | **5.56×** | **100 / 100** |

**Highlights:**
- **5.56× faster** than standard eager PyTorch execution (`5.22 ms` → `0.94 ms`).
- **1.79% lower median latency** than applying uniform fusion everywhere (`0.9390 ms` vs `0.9561 ms`), winning **6 out of 7 benchmark rounds**.
- **100% prediction agreement** across all 100 validation images, with maximum numerical error ≤ `1.10e-5` (see [`validation.csv`](results/20261213_202133_817155_graph_tune/validation.csv)).
- **Fewer GPU profiler events**: Across 5 inference calls, profiled events dropped from **755** (original) → **670** (folded) → **630** (shape-aware, including 40 custom CUDA events) in [`profiler.csv`](results/20261213_195219_976316_profile/profiler.csv).

---

### 2. Per-Shape Kernel Selection (Why One Size Doesn't Fit All)

MobileNetV2's 17 depthwise layers fall into **10 unique shapes**. Notice how the optimal kernel shifts as the spatial resolution shrinks and channel count grows:

![Per-Shape Kernel Latency Comparison](docs/figures/per_shape_kernel_comparison.png)

| Shape (`HxC_stride`) | Calls in Model | Folded PyTorch (`μs`) | Direct Fused (`μs`) | Tile 16×16 (`μs`) | Tile 32×8 (`μs`) | Selected Winner |
|---|---:|---:|---:|---:|---:|---|
| `112x32_s1` | 1 | 31.87 | **17.00** | 19.36 | 25.07 | `fused` |
| `112x96_s2` | 1 | 21.78 | **11.25** | 24.51 | 22.35 | `fused` |
| `56x144_s1` | 1 | 31.02 | **16.08** | 26.26 | 23.99 | `fused` |
| `56x144_s2` | 1 | 9.70 | **4.96** | 10.01 | 10.07 | `fused` |
| `28x192_s1` | 2 | 11.75 | **6.18** | 9.59 | 9.62 | `fused` |
| `28x192_s2` | 1 | 4.51 | **3.60** | 4.20 | 7.13 | `fused` |
| `14x384_s1` | 4 | 6.70 | 6.13 | **5.41** | 9.28 | `tile16` |
| `14x576_s1` | 2 | 9.16 | 8.75 | **7.37** | 13.29 | `tile16` |
| `14x576_s2` | 1 | **4.51** | 4.84 | 9.09 | 9.80 | `torch` |
| `7x960_s1` | 3 | **5.61** | 7.52 | 9.89 | 11.06 | `torch` |

**Takeaway for beginners:**
- **Large feature maps (`112×112` to `28×28`)**: `fused` wins (7 layer calls) because direct register reuse avoids shared-memory overhead.
- **Medium feature maps with many channels (`14×14`, stride 1)**: `tile16` wins (6 layer calls) because `16×16` shared-memory tiling fits the `14×14` plane cleanly and reuses border pixels.
- **Very small feature maps (`14×14` stride 2, `7×7`)**: `torch` wins (4 layer calls) because the output grid is too small (`7×7 = 49` pixels) to saturate custom block schedules compared to cuDNN/PyTorch's built-in kernels.

---

### 3. Round-by-Round Stability

![Round-by-Round Latency Stability](docs/figures/round_by_round_stability.png)

Across 7 randomized rounds (20 warm-ups + 100 timed requests per method per round), `shape_graph` stays consistently between **0.928 ms and 0.945 ms**, beating uniform fusion in **6 out of 7 rounds**.

---

## 📸 Step-by-Step Experiments & Screenshots

The project is structured as a 10-step guided journey. Below is what each step verifies along with its recorded terminal screenshot:

| Step | Command | What It Demonstrates |
|---|---|---|
| **01** | `nvidia-smi` | Verify GPU hardware, VRAM, and NVIDIA driver |
| **02** | `python run.py check` | Compile `cuda/kernels.cu` via NVRTC/nvcc and test kernel loading |
| **03** | `python run.py data` | Verify 100 Imagenette images, SHA-256 hashes, and preprocessing |
| **04** | `python run.py baseline` | Measure baseline MobileNetV2 eager latency |
| **05** | `python run.py shapes` | Inspect the 17 depthwise shapes and BatchNorm folding accuracy |
| **06** | `python run.py direct` | Compare PyTorch vs separate (unfused) CUDA kernels |
| **07** | `python run.py coalescing` | Compare column-major vs row-major (coalesced) thread mappings |
| **08** | `python run.py fusion` | Measure speedup from fusing `Conv + Bias + ReLU6` |
| **09** | `python run.py tiling` | Compare direct fusion against `16×16` and `32×8` shared-memory tiles |
| **10** | `python graph_tune.py` | Run full shape-aware tuning, 100-image validation, and 7-round benchmark |

### Final Result Screenshot (Step 10: Graph-Aware Selection)

![Step 10 - Graph-Aware Selection](screenshots/10_Graph_Aware_Selection.jpeg)

<details>
<summary><strong>Click to view Screenshots for Steps 01 – 09 (Environment, Coalescing, Fusion, Tiling)</strong></summary>

#### Step 01: GPU & Driver Check
![Step 01 - GPU](screenshots/01_GPU.png)

#### Step 02: CUDA Kernel Compilation Check
![Step 02 - CUDA](screenshots/02_CUDA.png)

#### Step 03: Dataset & Hash Verification
![Step 03 - Dataset](screenshots/03_Dataset.png)

#### Step 04: Baseline Eager Latency
![Step 04 - Baseline](screenshots/04_Baseline.png)

#### Step 05: Depthwise Layer Shapes & BatchNorm Folding
![Step 05 - Layers](screenshots/05_Layers.png)

#### Step 06: Basic CUDA vs PyTorch
![Step 06 - Basic CUDA](screenshots/06_Basic_CUDA.png)

#### Step 07: Memory Coalescing (Row vs Column Mapping)
![Step 07 - Coalescing](screenshots/07_Coalescing.png)

#### Step 08: Kernel Fusion (Separate vs Fused ReLU6)
![Step 08 - Fusion](screenshots/08_Fusion.png)

#### Step 09: Shared-Memory Tiling (Direct vs Tile16 vs Tile32)
![Step 09 - Tiling](screenshots/09_Tiling.png)

</details>

---

## 🚀 Quick Start: Run It Yourself

### Prerequisites
- Windows with an **NVIDIA GPU** and up-to-date NVIDIA driver (CUDA 12.8 compatible).
- **Python 3.13** (or compatible Python 3.10+ with matching PyTorch CUDA wheels).
- `NVRTC` (bundled with PyTorch CUDA) or `nvcc` for runtime CUDA compilation.

### 1. Set Up the Virtual Environment (PowerShell)

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
```

*(If you open a new PowerShell window later, just re-run `$py = ".\.venv\Scripts\python.exe"`.)*

### 2. Run the Full Shape-Aware Benchmark (Standalone)

You can jump straight to the final experiment — it compiles the CUDA kernels, tunes all 10 shapes on your GPU, validates all 100 images, and runs the 7-round benchmark automatically:

```powershell
& $py graph_tune.py
```

### 3. Or Run Individual Learning Steps

```powershell
& $py run.py check       # Compile & load CUDA kernels
& $py run.py data        # Verify dataset & preprocessing
& $py run.py baseline    # Benchmark original PyTorch model
& $py run.py shapes      # Inspect depthwise shapes & BN folding error
& $py run.py direct      # PyTorch vs separate CUDA kernels
& $py run.py coalescing  # Column vs row thread mapping
& $py run.py fusion      # Separate vs fused ReLU6
& $py run.py tiling      # Direct fusion vs 16x16 & 32x8 tiles
```

Each run saves its own timestamped logs, CSVs, and JSON summaries under `results/`.

### Optional: CPU Indexing Sanity Check

To verify the CUDA kernel arithmetic and indexing logic on CPU (POSIX shell with `g++`):

```sh
g++ -std=c++17 -O2 tests/cpu_test.cpp -o check_cpu
tail -n +2 tests/shapes.csv | ./check_cpu
```

---

## 📁 Project Structure

```text
PGC_Course_Project/
├── cuda/
│   └── kernels.cu              # Custom CUDA kernels (direct, fused, tile16, tile32)
├── src/
│   ├── driver.py               # Runtime CUDA compilation (NVRTC/nvcc) & kernel launcher
│   ├── model.py                # MobileNetV2 loader, BN folding, image preprocessing
│   ├── graphs.py               # CUDA Graph capture, replay & synchronized timing
│   ├── experiments.py          # Layer-level comparison helpers
│   └── metrics.py              # Latency percentiles, throughput & stats helpers
├── data/
│   ├── images/                 # 100 Imagenette validation images
│   ├── image_manifest.csv      # Image labels & SHA-256 hashes
│   └── IMAGE_SOURCE.txt        # Dataset attribution
├── weights/
│   └── mobilenet_v2-7ebf99e0.pth  # Pretrained TorchVision IMAGENET1K_V2 weights
├── docs/
│   ├── architecture.md         # Technical architecture & measurement protocol
│   └── figures/                # Generated result comparison charts
├── results/                    # Timestamped CSV/JSON logs from all recorded runs
├── screenshots/                # Terminal screenshots for Steps 01–10
├── tests/
│   ├── cpu_test.cpp            # Host C++ indexing verification
│   └── shapes.csv              # Test shapes for CPU verification
├── run.py                      # CLI for individual experiments (Steps 02–09)
├── graph_tune.py               # Main shape-aware tuner & full-model benchmark (Step 10)
├── refine.py                   # Additional refinement/search script
└── requirements.txt            # PyTorch & TorchVision CUDA 12.8 dependencies
```

---

## 📚 References & Evidence

- **Technical Deep-Dive:** See [`docs/architecture.md`](docs/architecture.md) for exact tolerances (`atol=1e-5`, `rtol=1e-4`), timing methodology, and CUDA Graph capture details.
- **Recorded Benchmark Data:** [`results/20261213_202133_817155_graph_tune/`](results/20261213_202133_817155_graph_tune/) (`test_summary.json`, `layers.csv`, `validation.csv`, `shape_comparison.csv`).
- **Pretrained Weights:** TorchVision `MobileNet_V2_Weights.IMAGENET1K_V2` ([PyTorch weights](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth)).
- **Image Dataset:** Bundled 100-image subset documented in [`data/IMAGE_SOURCE.txt`](data/IMAGE_SOURCE.txt).
