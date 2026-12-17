<p align="center">
  <h1 align="center"> <ins>RACE-6D</ins> 🎯<br>Real-time Accurate Coarse-to-finE object 6D Pose Transformer</h1>
  <p align="center">
    A transformer-based framework for 6D object pose estimation, extending RT-DETR with parallel pose heads to predict 3D rotation and translation of known objects from RGB / RGB-D images.
  </p>
  <div align="center">

  [![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch)](https://pytorch.org/)
  [![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python)](https://www.python.org/)
  [![BOP](https://img.shields.io/badge/Benchmark-BOP-orange)](https://bop.felk.cvut.cz/)
  [![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

  </div>
</p>

RACE6D is a 6D object pose estimation framework built on PyTorch. It extends **RT-DETR** (Real-Time Detection Transformer) with parallel pose-estimation heads (rotation, translation, keypoints, visibility) and is designed for the **BOP benchmark** datasets: LMO, YCBV, T-LESS, TUDL, HB, IC-BIN, and ITODD.

## 🔍 Overview

RACE6D treats 6D pose estimation as a **set-prediction problem**. Object queries are refined through a **DQE (Dynamic Query Enhancement) decoder**, and each query predicts a full pose — class, 2D box, 6D continuous rotation, depth, and keypoints — in parallel. Hungarian matching assigns predictions to ground truth during training, and pose supervision uses an ADD-S loss on sampled 3D model points.

## ✨ Highlights

- **End-to-end transformer** for joint detection + 6D pose estimation
- **DQE decoder** with 3 refinement layers for progressive pose refinement
- **6D continuous rotation** representation ([Zhou et al., CVPR 2019](https://arxiv.org/abs/1812.07035))
- **ADD-S loss** on sampled 3D model points with symmetry-aware matching
- **Registry + YAML-driven** architecture — swap backbones, encoders, or heads with a single config line
- **RGB and RGB-D** modalities supported

## 📦 Installation

### Dependencies

**Tested environment**: Python 3.10, PyTorch 2.7.0 + CUDA 12.8

Minimum requirements:
- Python ≥ 3.10
- PyTorch ≥ 2.0 with CUDA
- [PyTorch3D](https://github.com/facebookresearch/pytorch3d) — 3D rotation utilities (`rotation_6d_to_matrix`)
- [Open3D](http://www.open3d.org/) — 3D model loading
- [`torch_linear_assignment`](https://github.com/ivan-chai/torch-linear-assignment) — GPU-accelerated Hungarian matching

```bash
git clone https://github.com/Yoonwoo-Ha/RACE-6D.git && cd RACE-6D

# 1) Standard pip packages (numpy, scipy, opencv, tensorboard, ...)
pip install -r requirements.txt

# 2) Extra packages that need custom installation
pip install open3d
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
pip install git+https://github.com/ivan-chai/torch-linear-assignment.git
```

> **Note**: PyTorch3D installation can be version-sensitive. If the `pip install` from GitHub fails, follow the [official PyTorch3D install guide](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) that matches your PyTorch / CUDA combination.

### Datasets

Download the BOP datasets you want to train on from the [BOP benchmark website](https://bop.felk.cvut.cz/datasets/):

- [LM-O](https://bop.felk.cvut.cz/datasets/#LM-O)
- [YCB-V](https://bop.felk.cvut.cz/datasets/#YCB-V)
- [T-LESS](https://bop.felk.cvut.cz/datasets/#T-LESS)
- [TUD-L](https://bop.felk.cvut.cz/datasets/#TUD-L)
- [HB](https://bop.felk.cvut.cz/datasets/#HB)
- [IC-BIN](https://bop.felk.cvut.cz/datasets/#IC-BIN)
- [ITODD](https://bop.felk.cvut.cz/datasets/#ITODD)

Prepare the COCO annotations using the [RACE6D fork of BOP Toolkit](https://github.com/Yoonwoo-Ha/bop_toolkit).
Follow [README_RACE6D.md](https://github.com/Yoonwoo-Ha/bop_toolkit/blob/race6d-data/README_RACE6D.md)
for installation, conversion with `scripts/prepare_race6d_coco.py`, RGB-D export,
and preparation of the separate 3D keypoint cache. The converter expects raw
datasets under `~/Downloads/<dataset>/` by default; the guide explains how to
use a different location.

Update the dataset paths in `configs/race6d/r50vd/race6d_r50vd_{dataset}_rgb.yml` to match your local layout. Each dataset directory must contain the `models/` folder (3D CAD models are loaded by the criterion at initialization).

#### YCB-V objects 19 and 20

RACE-6D trains YCB-V objects 19 and 20 in a model frame whose origin is moved to their symmetry centre `P`, so their
symmetries become pure rotations. Prepare YCB-V in this order:

1. Shift the meshes with `sub/process_models.py` (vertices `v - P`; run it on `models/` and `models_eval/`).
2. Shift the ground-truth poses with `sub/process_scene_gt.py` (`t + R @ P`; set `base_folder` at the bottom of the
   script and run it for every split you convert), then build the COCO annotations.
   Keep `need_aligned: False` in the configs; `True` would shift the poses a second time.
3. Build the keypoint cache (`sub/test_kpt.ipynb`) from the shifted `models_eval/`.

At inference, the postprocessor maps these two objects back to the original BOP model frame (`t - R @ P`, set by
`aligned_offsets` in the YCB-V configs) when it is called with `cam_K`, so BOP results use the original BOP models.

## 🧠 Pretrained Checkpoints

For timed CSV generation, see the [BOP19 inference benchmark](#bop19-inference-benchmark).

The following downloads contain the inference EMA weights only. Optimizer,
LR-scheduler, scaler, and other training-resume states are intentionally
excluded, reducing each file to approximately 147–148 MiB.

| Dataset | Input | BOP AR | Training epoch | Config | Checkpoint |
|---------|-------|-------:|---------------:|--------|------------|
| LM-O | RGB | 0.669 | 50 | `race6d_r50vd_lmo_rgb.yml` | [Download](https://drive.google.com/open?id=1b-Tgju9JtF1Apj1IGzLhE98agMrFq5O3) |
| YCB-V | RGB | 0.782 | 66 | `race6d_r50vd_ycbv_rgb_bop.yml` | [Download](https://drive.google.com/open?id=1Ai2ZAN7hF-_JfTUwIR35ibMPcgXTGyPA) |
| YCB-V | RGB-D | 0.836* | 77 + 6 | `race6d_r50vd_ycbv_rgbd_ft_bop.yml` | [Download](https://drive.google.com/open?id=1CGzNoRn7g5arxQc5i7M0ywEA9y63PTGn) |
| YCB-V | RGB-D (stage 1) | 0.804* | 77 | `race6d_r50vd_ycbv_rgbd_bop.yml` | [Download](https://drive.google.com/open?id=1MKS1zD6eNq0wH8nO6DJnOhF8LuvYD5Qm) |
| T-LESS | RGB | 0.680 | 30 | `race6d_r50vd_tless_rgb.yml` | [Download](https://drive.google.com/open?id=1QNF0Q6DY6V5-MbIUoWgHU-TOqOmXsgCv) |
| T-LESS | RGB-D | 0.755 | 27 | `race6d_r50vd_tless_rgbd.yml` | [Download](https://drive.google.com/open?id=1BBXt4qXtCHyCUPipGpfavu6_Xy7a7LIS) |
| TUD-L | RGB | 0.802 | 34 | `race6d_r50vd_tudl_rgb.yml` | [Download](https://drive.google.com/open?id=1i2vBKWWseL9W5-8es0RdJLlapXHeXKqq) |
| HB | RGB | 0.682 | 40 | `race6d_r50vd_hb_rgb.yml` | [Download](https://drive.google.com/open?id=1tdstbkLSvi8QiHSVgYqqci4i59CxHcqk) |
| IC-BIN | RGB | 0.597 | 29 | `race6d_r50vd_icbin_rgb.yml` | [Download](https://drive.google.com/open?id=1iOo6LbSpFtaZQVk_A63OU2LAUxEXk_yy) |

\* Local BOP Toolkit evaluation.

Evaluate an EMA-only checkpoint with the matching config:

```bash
python tools/train.py \
    -c configs/race6d/r50vd/race6d_r50vd_lmo_rgb.yml \
    --test-only -r path/to/race6d_r50vd_lmo_rgb_ema.pth
```

For fine-tuning, load these weights with `-t`. They are not full training
checkpoints and must not be used to resume optimizer state.

Notes on the configs of the released checkpoints:

- The configs reproduce the training settings of the released checkpoints. HB and TUD-L were trained with a
  principal-point zoom augmentation that is now the zoom mode of `PoseAugmentation`; for objects cut by the image
  border, `PoseAugmentation` recomputes the box from the in-frame amodal mask, as the dataset defines it.
- The YCB-V RGB and RGB-D stage-1 checkpoints were trained with an earlier version of this code base; their weights
  were converted to the current model with unchanged predictions. One config is used for training and inference;
  the `*_bop.yml` variants only turn off the auxiliary outputs (`vis_enc: False`).
- YCB-V RGB-D is trained in two stages. Stage 1 (`race6d_r50vd_ycbv_rgbd.yml`) is released as
  `race6d_r50vd_ycbv_rgbd_ema.pth`. Stage 2 fine-tunes it for 6 epochs of an 80-epoch FlatCosine schedule with
  `race6d_r50vd_ycbv_rgbd_ft.yml`:
  `python tools/train.py -c configs/race6d/r50vd/race6d_r50vd_ycbv_rgbd_ft.yml -t race6d_r50vd_ycbv_rgbd_ema.pth --use-amp`
- YCB-V RGB-D stage 1 reads depth in meters (`depth_norm: meters` in the dataset config). Stage 2 uses the default,
  `clip_zmax`, which clips depth at `depth_z_max_mm` (2000 mm) and divides by it.

The ITODD checkpoint is withheld pending re-evaluation on the official BOP
server.

<details>
<summary>SHA-256 checksums</summary>

```text
668c57e08606dc335c7abdc50bf5f51d9272e97e572a9852dae2f5a343705258  race6d_r50vd_lmo_rgb_ema.pth
c83bffa2e5f3a7f1e0a73def9ac0ccc28e55d959fb334e2f0e23dda9547a9ae3  race6d_r50vd_ycbv_rgb_ema.pth
c1528c9a7d068401d05a4434befd41545edcc838fcb295b473275c4713eea1a5  race6d_r50vd_ycbv_rgbd_ema.pth
adf07ecfb2323b520321f912ff3a40be77de2be578e71f5173c103bb0e825bbd  race6d_r50vd_ycbv_rgbd_ft_ema.pth
03430ec1625f5eac3b37bd45c7dea56b901076bce4027d568fc9af0fed341cc7  race6d_r50vd_tless_rgb_ema.pth
7f76b9e05a289f362fd0fe84710660c283a6192458031f348c8ccef9fb93eb6c  race6d_r50vd_tless_rgbd_ema.pth
7121587403f50c80109700cf75ca1c24d332f0e6fdcf86a256114555a9bbcafd  race6d_r50vd_tudl_rgb_ema.pth
e695e33dec4dba1241ab4a9f4e7b7c67fa2f9f3eacf8563cb1f445c39eaf61f9  race6d_r50vd_hb_rgb_ema.pth
62703895f5b6f687edae58e50089fd3bec2a54f2c0fed0e7aca5343a5ec0ef11  race6d_r50vd_icbin_rgb_ema.pth
```

</details>

## 🚀 Getting Started

### 1. Train

Single-GPU:

```bash
python tools/train.py -c configs/race6d/r50vd/race6d_r50vd_lmo_rgb.yml --use-amp
```

Multi-GPU distributed:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master-port=8989 \
    tools/train.py -c configs/race6d/r50vd/race6d_r50vd_lmo_rgb.yml --use-amp
```

Resume or fine-tune:

```bash
# Resume
python tools/train.py -c configs/race6d/r50vd/race6d_r50vd_lmo_rgb.yml \
    -r output/race6d_r50vd_lmo_rgb/last.pth

# Fine-tune from pretrained weights
python tools/train.py -c configs/race6d/r50vd/race6d_r50vd_lmo_rgb.yml \
    -t path/to/pretrained.pth
```

Override config values from the CLI:

```bash
python tools/train.py -c config.yml -u key1=value1 key2=value2
```

### 2. Evaluate

```bash
python tools/train.py -c configs/race6d/r50vd/race6d_r50vd_lmo_rgb.yml \
    --test-only -r path/to/checkpoint.pth
```

With `--test-only`, the evaluator reports COCO box metrics. For BOP-format results, call the postprocessor with the
image intrinsics, `postprocessor(outputs, orig_target_sizes, cam_K=K)`: it then returns egocentric rotations and
translations in millimeters in the original BOP model frame.

To also report BOP19 AR (VSD / MSSD / MSPD) after every epoch and with `--test-only`, add a `bop_eval` block to the
config. It runs the official BOP toolkit and keeps the top-5 checkpoints by AR. See
[src/solver/README.md](src/solver/README.md) for the paths it needs.

#### BOP19 inference benchmark

[tools/benchmark_bop.py](tools/benchmark_bop.py) runs one forward pass per target image at batch size 1
and writes a [BOP19 localization CSV](https://bop.felk.cvut.cz/challenges/bop-challenge-2019/).
The examples below use the released YCB-V RGB and **stage 2** RGB-D checkpoints from the table above.
Use the corresponding YAML for each checkpoint, since activation functions, decoder output layers and
depth normalization can differ even when the parameter shapes match.

Run from the repository root after installation. Place the EMA files in `checkpoints/` and set
`YCBV` to the original BOP dataset directory. CSV generation needs `test_targets_bop19.json` and
`test/<scene>/scene_camera.json`, `rgb/<image>.png` (8-bit RGB) and, for RGB-D, `depth/<image>.png`
(16-bit depth) under each scene. You can skip COCO conversion, mesh alignment and keypoint cache
generation for this benchmark.

```bash
YCBV=/path/to/ycbv

python tools/benchmark_bop.py \
  -c configs/race6d/r50vd/race6d_r50vd_ycbv_rgb_bop.yml \
  -r checkpoints/race6d_r50vd_ycbv_rgb_ema.pth \
  --dataset-dir "$YCBV" --cuda-graph -o bop_results/race6drgb_ycbv-test.csv

python tools/benchmark_bop.py \
  -c configs/race6d/r50vd/race6d_r50vd_ycbv_rgbd_ft_bop.yml \
  -r checkpoints/race6d_r50vd_ycbv_rgbd_ft_ema.pth \
  --dataset-dir "$YCBV" --cuda-graph -o bop_results/race6drgbd_ycbv-test.csv
```

Omit `--cuda-graph` for eager PyTorch. When requested, graph capture must succeed or the run stops.
Use `-d cuda:1` to select a GPU, `--split` for a different image directory, and `--overwrite` to
replace an existing CSV. Use a separate output filename when comparing modes.

**Timing.** The CSV records wall time in seconds for all poses in an image. Timing starts after
reading camera metadata and decoding the PNGs. It includes camera tensor preparation, resizing,
normalization, host-to-device transfers, graph input copies where applicable, the model,
postprocessing, sorting and a blocking copy of the final pose results to CPU memory.
It ends before CSV formatting and file writes. Model loading, synthetic warm-up (100 frames by
default), graph capture and graph warm-up are one-time setup costs. All target frames contribute
to the mean, median and P95. FPS is the reciprocal of mean latency in seconds.

**Local benchmark results on RTX 3090.** We ran each released EMA checkpoint once on all
BOP19 target images at batch size 1. The reference system used an RTX 3090 and a Core i9-12900K.
The last column gives mean latency on an RTX 5090 with a Core i7-14700K for comparison.
Both systems used PyTorch 2.7.0, torchvision 0.22.0, CUDA 12.8, CUDA Graphs and FP32 tensors
with TF32 enabled. The model input was 640 × 480. Timing includes preprocessing and the final
transfer of pose estimates to CPU memory.

| Dataset | Input | Images | BOP19 AR | 3090 mean (ms) | 3090 P95 (ms) | 3090 FPS | 5090 mean (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| YCB-V | RGB | 900 | 0.782 | 7.936 | 7.962 | 126.0 | 4.273 |
| YCB-V | RGB-D (stage 2) | 900 | 0.836 | 8.543 | 8.574 | 117.1 | 4.330 |
| YCB-V | RGB-D (stage 1) | 900 | 0.804 | 8.445 | 8.472 | 118.4 | 4.436 |
| LM-O | RGB | 200 | 0.669 | 8.445 | 8.476 | 118.4 | 4.355 |
| T-LESS | RGB | 1000 | 0.680 | 10.762 | 10.941 | 92.9 | 6.715 |
| T-LESS | RGB-D | 1000 | 0.755 | 10.846 | 11.023 | 92.2 | 6.805 |
| TUD-L | RGB | 600 | 0.802 | 8.413 | 8.441 | 118.9 | 4.295 |
| HB | RGB | 300 | [0.682](https://bop.felk.cvut.cz/sub_info/36204/) | 8.400 | 8.424 | 119.0 | 4.484 |
| IC-BIN | RGB | 150 | 0.597 | 8.386 | 8.416 | 119.3 | 4.463 |

For T-LESS and HB, pass `--split test_primesense`. T-LESS timing includes resizing from 720 × 540.
We evaluated the RTX 3090 CSVs locally with public BOP19 test annotations for every row except HB.
For HB, the table pairs the [previous BOP server AR](https://bop.felk.cvut.cz/sub_info/36204/)
with newly measured latency. HB and ITODD require server evaluation for test poses.

**LM-O checkpoints.** The table uses the downloadable 50-epoch RGB checkpoint.
The [LM-O RGB submission](https://bop.felk.cvut.cz/sub_info/43172/) used a different checkpoint
(epoch 58, GELU/SiLU). A separate RTX 3090 run with that checkpoint reproduced 0.683 AR locally
at 8.346 ms per image.

**Depth input.** The released RGB-D networks for YCB-V and T-LESS take depth as a fourth input
channel. The separate [LM-O depth refinement submission](https://bop.felk.cvut.cz/sub_info/43173/)
uses an RGB network and applies depth only in postprocessing to refine translation.
The benchmark commands above run without depth refinement.

For AR, evaluate the CSV separately with the [BOP Toolkit](https://github.com/thodan/bop_toolkit).
Use the original BOP evaluation meshes and ground truth. With the toolkit and C++ renderer installed,
set `TOOLKIT` and `RENDERER_BUILD` to their absolute paths and run the following from the RACE-6D root.

```bash
export BOP_PATH="$(dirname "$YCBV")"
export PYTHONPATH="$TOOLKIT:$RENDERER_BUILD${PYTHONPATH:+:$PYTHONPATH}"
python "$TOOLKIT/scripts/eval_bop19_pose.py" --renderer_type=cpp \
  --results_path="$PWD/bop_results" --eval_path="$PWD/bop_eval_results" \
  --result_filenames=race6drgb_ycbv-test.csv,race6drgbd_ycbv-test.csv
```

### 3. Pose options

| Key | Where | Values |
|-----|-------|--------|
| `rot_repr` | top level (shared by decoder, criterion, matcher and postprocessor) | `ego` (default, released checkpoints): the network regresses the camera-frame rotation. `allo`: it regresses the allocentric rotation, converted to egocentric with the translation direction (GT in training, prediction at inference). |
| `depth_norm` | RGB-D dataset | `clip_zmax` (default) or `meters` |
| `aligned_offsets` | `RACE6DPostProcessor` | `{category_id: [x, y, z]}` in mm, for objects trained in a shifted model frame (YCB-V 19/20) |
| `iou_threshold` | `HungarianMatcher` | drops matched pairs whose box IoU is below it (`0`, the default, keeps all; TUD-L uses `0.25`) |
| `eval_idx` | `RACE6DTransformer_DQE` | decoder layer used at inference (`-1` = last), also with `vis_enc: True` |

`rot_repr: allo` needs `cam_K` in the postprocessor to return egocentric rotations; without it the raw allocentric
rotation is returned.

### 4. TensorBoard

```bash
tensorboard --logdir=output/race6d_r50vd_lmo_rgb/summary/ --port=8989
```

### 5. Export & profile

```bash
python tools/export_onnx.py -c config.yml -r checkpoint.pth --check
python tools/run_profile.py -c config.yml
```

## 🧠 Architecture

```
Image [B, 3, H, W]
      │
      ▼
 PResNet backbone          (multi-scale features, strides 8 / 16 / 32)
      │
      ▼
 Hybrid Encoder            (multi-scale fusion → 256-d features)
      │
      ▼
 RACE6D Transformer-DQE    (3 refinement layers, object queries)
      │
      ├── class logits
      ├── 2D boxes
      ├── 6D rotation      → rotation_6d_to_matrix
      ├── depth / translation
      ├── keypoints
      └── visibility
```

The model is assembled declaratively through a **registry + factory + dependency-injection** system in `src/core/workspace.py`. Components are registered with `@register()`, sub-components are wired via `__inject__`, and the entire pipeline — model, optimizer, data — is defined in YAML.

### Configuration composition

YAML configs use `__include__` for hierarchical composition:

```
race6d_r50vd_lmo_rgb.yml
├── __include__: ../../dataset/coco_detection.yml   # base dataset
├── __include__: ../../runtime.yml                   # runtime settings
├── __include__: ../include/dataloader.yml           # augmentation pipeline
├── __include__: ../include/optimizer.yml            # AdamW, LR schedule, EMA
├── __include__: ../include/race6d_r50vd_best.yml    # model architecture
└── Local overrides (num_classes, paths, loss weights, ...)
```

## 🗃️ Code Structure

```graphql
├── configs/race6d/
│   ├── include/                      # Shared config fragments (model, optimizer, dataloader)
│   └── r50vd/                        # Per-dataset configs (LMO, YCBV, T-LESS, TUD-L, HB, IC-BIN, ITODD)
├── src/
│   ├── core/workspace.py             # Registry, factory, DI
│   ├── core/yaml_config.py           # Lazy YAML config loader
│   ├── nn/backbone/                  # PResNet and variants
│   ├── zoo/race6d/
│   │   ├── race6d.py                 # Main model (composition)
│   │   ├── hybrid_encoder.py         # Multi-scale encoder
│   │   ├── race6d_decoder_dqe.py     # DQE decoder (core research)
│   │   ├── race6d_criterion_addr.py  # ADD-S loss and matcher supervision
│   │   ├── race6d_postprocessor.py   # Pose decoding at inference
│   │   ├── matcher.py                # Hungarian matcher
│   │   └── denoising.py              # Query denoising
│   ├── solver/
│   │   ├── pose_solver.py            # PoseSolver (main task)
│   │   └── pose_engine.py            # Training loop
│   └── data/
│       ├── dataset/coco_dataset.py   # COCO-format with pose annotations
│       └── transforms/_transforms.py # Pose-specific augmentation
├── tools/
│   ├── train.py                      # Main entry point
│   ├── export_onnx.py                # ONNX export
│   ├── benchmark_bop.py              # BOP19 CSV and batch-one latency
│   └── run_profile.py                # Profiling
└── output/                           # Checkpoints, logs, TensorBoard summaries
```

## 🧩 Task Dispatch

`tools/train.py` reads `task` from the YAML config and dispatches to the appropriate solver:

| `task` value       | Solver           | Purpose                  |
|--------------------|------------------|--------------------------|
| `pose_estimation`  | `PoseSolver`     | Main 6D pose task        |
| `kpt_estimation`   | `KptSolver`      | Keypoint-only training   |
| `classification`   | `ClasSolver`     | Classification baselines |

## ⚙️ Deploy Mode

For inference, call `model.deploy()` to fuse `BatchNorm` into `Conv` layers (RepVGG-style reparameterization in `HybridEncoder`). Always call this before ONNX export or benchmarking.

```python
model.eval()
model.deploy()
```

## 📁 Supported Datasets

| Dataset | Modality | Config |
|---------|----------|--------|
| LM-O    | RGB      | `configs/race6d/r50vd/race6d_r50vd_lmo_rgb.yml`   |
| YCB-V   | RGB / RGB-D | `configs/race6d/r50vd/race6d_r50vd_ycbv_rgb.yml`, `..._rgbd.yml`, `..._rgbd_ft.yml` |
| T-LESS  | RGB / RGB-D | `configs/race6d/r50vd/race6d_r50vd_tless_rgb.yml`, `..._rgbd.yml` |
| TUD-L   | RGB      | `configs/race6d/r50vd/race6d_r50vd_tudl_rgb.yml`  |
| HB      | RGB      | `configs/race6d/r50vd/race6d_r50vd_hb_rgb.yml`    |
| IC-BIN  | RGB      | `configs/race6d/r50vd/race6d_r50vd_icbin_rgb.yml` |
| ITODD   | RGB      | `configs/race6d/r50vd/race6d_r50vd_itodd_rgb.yml` |

## 🙏 Acknowledgements

RACE6D builds on ideas and code from:

- [RT-DETR / RT-DETRv2](https://github.com/lyuwenyu/RT-DETR) — real-time detection transformer backbone
- [PyTorch3D](https://github.com/facebookresearch/pytorch3d) — 3D geometry and rotation utilities
- [BOP Toolkit (RACE6D fork)](https://github.com/Yoonwoo-Ha/bop_toolkit) — dataset preparation and benchmark evaluation, based on the [upstream BOP Toolkit](https://github.com/thodan/bop_toolkit)
- [Zhou et al., CVPR 2019](https://arxiv.org/abs/1812.07035) — 6D continuous rotation representation

## 📝 Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{ha2026race6d,
  title     = {RACE-6D: Real-time Accurate Coarse-to-finE object 6D Pose Transformer},
  author    = {Ha, Yoonwoo and Moon, Hyungpil},
  booktitle = {CVPR 2026 (Findings)},
  year      = {2026}
}
```

## 📬 Contact

For questions, feedback, or collaboration, please open an issue on GitHub or contact the maintainer via the repository page.
