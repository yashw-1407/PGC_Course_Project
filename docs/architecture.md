# Architecture and measurements

## Inference path

```mermaid
flowchart TD
    A["100 Imagenette images and pretrained weights"] --> B["Normalize images and load MobileNetV2"]
    B --> C["Original scores for comparison"]
    B --> D["Fold batch normalization into 17 depthwise convolutions"]
    D --> E["Group by input size, channels and stride"]
    E --> F["Capture and check four candidates per shape"]
    F --> G["Select the lowest valid median for each shape"]
    G --> H["Bind choices and capture full model graphs"]
    D --> I["Folded and uniform fusion controls"]
    I --> H
    B --> J["Original model graph"]
    J --> K["Validate scores and top predictions"]
    C --> K
    H --> K
    K --> L["Benchmark validated graphs and original eager model"]
```

## Source map

- `run.py` handles individual experiments and records the software environment.
- `src/model.py` verifies hashes and preprocesses RGB images with the TorchVision IMAGENET1K_V2 transform. The input is FP32 NCHW, 1 × 3 × 224 × 224. The original model stays intact. Only its copy receives modified depthwise blocks. Pointwise layers, shortcuts and the classifier retain their operations.
- `cuda/kernels.cu` implements direct, activation and tiled kernels. `src/driver.py` compiles CUDA C++ and launches kernels on the current PyTorch stream.
- `src/experiments.py` and `src/metrics.py` support layer comparisons and timing. The column mapping is a control. The row mapping places adjacent outputs on adjacent threads. Stride two can still produce strided input reads.
- `src/graphs.py` owns graph capture, input buffers, replay and synchronized measurement. Each inference copies the GPU input into a stable GPU buffer before graph replay.
- `graph_tune.py` discovers shapes, measures candidates, binds the selections and compares complete models. The final command recomputes its choices on the current GPU.

## Selection

A 3 × 3 depthwise filter processes one channel at a time with padding one. The four alternatives are folded PyTorch with ReLU6, direct fused CUDA, and fused CUDA with 16 × 16 or 32 × 8 thread blocks. Tiled kernels share a patch with its border. Sharing saves repeated reads but costs extra loads and synchronization.

Each captured candidate is checked on a real activation, large random values and corner inputs. Score comparisons use absolute tolerance 1e-5 and relative tolerance 1e-4. CUDA events time eight graph replays of 32 repeated layer calls per trial. The inputs are fixed during timing. Nine trials vary candidate order. The lowest valid median wins for each shape. Repeated shapes share a choice.

## Full-model tests

The original graph, folded graph, uniform fused graph and selected graph must match the original model within tolerance and agree on top-1 predictions across 100 images. Duplicate plans are timed once. Ordinary PyTorch execution is the reference.

Seven rounds vary method order. Each method gets 20 warm-ups and 100 timed requests per round. The host timer includes dispatch and synchronization. Image decoding, host-to-device transfer, tuning and graph capture are excluded. Layers use microseconds, whole-model calls use milliseconds. Throughput is 1000 divided by mean milliseconds per request. The p95 is the nearest-rank 95th percentile.

Use `layers.csv` and `trials.csv` to review choices, `validation.csv` to review predictions, and `test.csv` and `test_summary.json` to verify timing. The measured winner is recorded in `lowest_median.json`. Use the same run for numerator and denominator when reporting speedup.

## Optional CPU indexing check

From the project root in a POSIX shell with g++ installed, run the two commands below. The host test checks arithmetic and indexing across ten shapes. CUDA synchronization and device speed require a GPU.

```sh
g++ -std=c++17 -O2 tests/cpu_test.cpp -o check_cpu
tail -n +2 tests/shapes.csv | ./check_cpu
```
