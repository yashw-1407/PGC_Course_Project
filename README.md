# Shape-Aware CUDA Kernel Optimization and Fusion for Low-Latency MobileNetV2 Vision Inference

Can a different kernel for each depthwise convolution shape improve batch-one latency over one fused kernel everywhere? This project measures both strategies on the same pretrained MobileNetV2.

## Run on Windows

Use PowerShell in the folder containing `run.py`. The recorded environment used Python 3.13.5, PyTorch 2.10.0+cu128, TorchVision 0.25.0+cu128 and an RTX 4050 Laptop GPU with NVIDIA driver 610.91. A compatible NVIDIA GPU and driver are needed for CUDA tests. The driver module looks for NVRTC and falls back to nvcc if available.

For a new environment, run these commands individually.

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
```

In a new PowerShell window with an existing environment, repeat only the line assigning $py.

## Manual experiments

| Step | PowerShell command | Purpose |
|---|---|---|
| 01 | `nvidia-smi` | Inspect GPU and driver |
| 02 | `& $py run.py check` | Compile and load CUDA kernels |
| 03 | `& $py run.py data` | Check image hashes, classes and preprocessing |
| 04 | `& $py run.py baseline` | Time the original network |
| 05 | `& $py run.py shapes` | Inspect layer shapes and folding error |
| 06 | `& $py run.py direct` | Compare PyTorch with separate CUDA operations |
| 07 | `& $py run.py coalescing` | Compare thread mappings |
| 08 | `& $py run.py fusion` | Compare separate and fused ReLU6 |
| 09 | `& $py run.py tiling` | Compare direct fusion with two tile sizes |
| 10 | `& $py graph_tune.py` | Tune by shape, validate predictions and benchmark whole models |

Step 10 runs independently after installation. It measures fresh choices from the bundled images, model and GPU. It needs no earlier run or saved plan. Each Python command writes to a new timestamped folder under `results/`. Identical kernel plans share one timing measurement.

## Recorded results

The final RTX 4050 run is in [the recorded benchmark folder](results/20261213_202133_817155_graph_tune/). Its screenshot is [10_Graph_Aware_Selection.jpeg](screenshots/10_Graph_Aware_Selection.jpeg). The original terminal heading calls this Experiment 16. Step 10 is its position in this shorter workflow.

| Configuration | Median ms | p95 ms | Images/s |
|---|---:|---:|---:|
| Original, ordinary execution | 5.22180 | 8.9203 | 172.40 |
| Original, CUDA Graph | 1.01545 | 1.2413 | 950.27 |
| Folded PyTorch, CUDA Graph | 0.99800 | 1.1781 | 977.30 |
| Uniform fusion, CUDA Graph | 0.95610 | 1.0676 | 1029.37 |
| Shape-aware, CUDA Graph | 0.93900 | 1.1058 | 1038.88 |

The shape-aware path used fused CUDA for seven calls, Tile16 for six and folded PyTorch for four. It agreed with the original top prediction on all 100 validation images. This measures agreement, not ground-truth accuracy.

The 5.56× speedup over ordinary execution includes CUDA Graphs. The shape-aware median was 1.79% below uniform fusion in the same run and lower in six of seven rounds. Uniform fusion had lower p95 latency. These observations apply to this setup. Timing used one preprocessed image already on the GPU.

### Reading the original evidence

The screenshots and raw results predate the source cleanup. Their file hashes describe the code used for the recorded runs. The original final run included a sixth comparison, `old_graph` (0.96765 ms median), based on an earlier tuning method. That row remains in the raw evidence. New runs omit this historical comparison and no longer load the old plan. New measurements and kernel choices may differ. The cleaned workflow has not been rerun on the RTX 4050.

See [architecture and measurements](docs/architecture.md). The dataset and model are included for course evaluation. See [image sources](data/IMAGE_SOURCE.txt) and the [TorchVision weights](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth). Keep the images and screenshots containing local account paths private.
