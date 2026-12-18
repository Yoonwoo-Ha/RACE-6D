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

The three-layer Dynamic Query Enhancement (DQE) decoder predicts classes, boxes, keypoints,
[6D rotations](https://arxiv.org/abs/1812.07035) and translations. Training uses Hungarian matching
and a symmetry-aware pose loss on sampled model points.

## Installation

Tested with Python 3.10, PyTorch 2.7.0, torchvision 0.22.0 and CUDA 12.8.

```bash
git clone https://github.com/Yoonwoo-Ha/RACE-6D.git
cd RACE-6D
pip install -r requirements.txt
pip install open3d
pip install git+https://github.com/facebookresearch/pytorch3d.git
pip install git+https://github.com/ivan-chai/torch-linear-assignment.git
```

For build requirements, see the [PyTorch3D installation guide](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).

## Pretrained checkpoints

Choose the matching YAML and EMA weights. Save weights in `checkpoints/` using the filenames
in the checksum list. Use `-t` for fine-tuning and a full training checkpoint for `-r` when resuming.

### BOP19 inference benchmark

**RTX 3090 · Core i9-12900K · 640 × 480 input · batch 1**

<table width="100%">
<thead><tr><th width="150">Dataset</th><th width="160">Input</th><th width="110">AR</th><th width="150">PyTorch<br>ms</th><th width="150">TRT&nbsp;FP16<br>ms</th><th width="230">FPS<br>PyTorch/TRT</th><th width="130">Epochs</th><th width="130">Config</th><th width="170">EMA</th></tr></thead>
<tbody>
<tr><td align="center">LM-O</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/43172/">0.683</a></td><td align="center">8.348</td><td align="center">2.142</td><td align="center">119.8&nbsp;/&nbsp;466.8</td><td align="center">58</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_lmo_rgb_epoch58.yml">YAML</a></td><td align="center"><a href="https://github.com/Yoonwoo-Ha/RACE-6D/releases/download/lmo-epoch58/lmo_epoch58_ema.pth">Download</a></td></tr>
<tr><td align="center">LM-O</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/43173/">0.733</a></td><td align="center">8.973</td><td align="center">2.725</td><td align="center">111.4&nbsp;/&nbsp;367.0</td><td align="center">58</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_lmo_rgb_epoch58.yml">YAML</a></td><td align="center"><a href="https://github.com/Yoonwoo-Ha/RACE-6D/releases/download/lmo-epoch58/lmo_epoch58_ema.pth">Download</a></td></tr>
<tr><td align="center">YCB-V</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/35704/">0.782</a></td><td align="center">7.936</td><td align="center">2.136</td><td align="center">126.0&nbsp;/&nbsp;468.3</td><td align="center">66</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_ycbv_rgb_bop.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1Ai2ZAN7hF-_JfTUwIR35ibMPcgXTGyPA">Download</a></td></tr>
<tr><td align="center">YCB-V</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56634/">0.831</a></td><td align="center">8.677</td><td align="center">2.878</td><td align="center">115.2&nbsp;/&nbsp;347.5</td><td align="center">66</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_ycbv_rgb_bop.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1Ai2ZAN7hF-_JfTUwIR35ibMPcgXTGyPA">Download</a></td></tr>
<tr><td align="center">YCB-V</td><td align="center">RGB-D</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/42984/">0.836</a></td><td align="center">8.543</td><td align="center">2.336</td><td align="center">117.1&nbsp;/&nbsp;428.0</td><td align="center">77 + 6</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_ycbv_rgbd_ft_bop.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1CGzNoRn7g5arxQc5i7M0ywEA9y63PTGn">Download</a></td></tr>
<tr><td align="center">T-LESS</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36223/">0.680</a></td><td align="center">10.762</td><td align="center">4.669</td><td align="center">92.9&nbsp;/&nbsp;214.2</td><td align="center">30</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_tless_rgb.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1QNF0Q6DY6V5-MbIUoWgHU-TOqOmXsgCv">Download</a></td></tr>
<tr><td align="center">T-LESS</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56632/">0.727</a></td><td align="center">11.508</td><td align="center">5.440</td><td align="center">86.9&nbsp;/&nbsp;183.8</td><td align="center">30</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_tless_rgb.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1QNF0Q6DY6V5-MbIUoWgHU-TOqOmXsgCv">Download</a></td></tr>
<tr><td align="center">T-LESS</td><td align="center">RGB-D</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36203/">0.755</a></td><td align="center">10.846</td><td align="center">4.959</td><td align="center">92.2&nbsp;/&nbsp;201.7</td><td align="center">27</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_tless_rgbd.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1BBXt4qXtCHyCUPipGpfavu6_Xy7a7LIS">Download</a></td></tr>
<tr><td align="center">TUD-L</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/35708/">0.802</a></td><td align="center">8.413</td><td align="center">2.151</td><td align="center">118.9&nbsp;/&nbsp;465.0</td><td align="center">34</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_tudl_rgb.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1i2vBKWWseL9W5-8es0RdJLlapXHeXKqq">Download</a></td></tr>
<tr><td align="center">TUD-L</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56633/">0.893</a></td><td align="center">8.931</td><td align="center">2.684</td><td align="center">112.0&nbsp;/&nbsp;372.6</td><td align="center">34</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_tudl_rgb.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1i2vBKWWseL9W5-8es0RdJLlapXHeXKqq">Download</a></td></tr>
<tr><td align="center">HB</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36204/">0.682</a></td><td align="center">8.400</td><td align="center">2.132</td><td align="center">119.0&nbsp;/&nbsp;469.1</td><td align="center">40</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_hb_rgb.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1tdstbkLSvi8QiHSVgYqqci4i59CxHcqk">Download</a></td></tr>
<tr><td align="center">HB</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56629/">0.768</a></td><td align="center">9.157</td><td align="center">2.867</td><td align="center">109.2&nbsp;/&nbsp;348.8</td><td align="center">40</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_hb_rgb.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1tdstbkLSvi8QiHSVgYqqci4i59CxHcqk">Download</a></td></tr>
<tr><td align="center">IC-BIN</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36389/">0.597</a></td><td align="center">8.386</td><td align="center">2.121</td><td align="center">119.3&nbsp;/&nbsp;471.4</td><td align="center">29</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_icbin_rgb.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1iOo6LbSpFtaZQVk_A63OU2LAUxEXk_yy">Download</a></td></tr>
<tr><td align="center">IC-BIN</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56630/">0.656</a></td><td align="center">9.118</td><td align="center">2.835</td><td align="center">109.7&nbsp;/&nbsp;352.7</td><td align="center">29</td><td align="center"><a href="configs/race6d/r50vd/race6d_r50vd_icbin_rgb.yml">YAML</a></td><td align="center"><a href="https://drive.google.com/open?id=1iOo6LbSpFtaZQVk_A63OU2LAUxEXk_yy">Download</a></td></tr>
<tr><td align="center">ITODD</td><td align="center">RGB<br>(gray)</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56675/">0.320</a></td><td align="center">13.804</td><td align="center">6.913</td><td align="center">72.4&nbsp;/&nbsp;144.7</td><td align="center">29</td><td align="center">-</td><td align="center">-</td></tr>
<tr><td align="center">ITODD</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56676/">0.418</a></td><td align="center">15.213</td><td align="center">8.149</td><td align="center">65.7&nbsp;/&nbsp;122.7</td><td align="center">29</td><td align="center">-</td><td align="center">-</td></tr>
</tbody>
</table>

AR links to the PyTorch BOP19 server results. RTX 3090 timings include preprocessing, transfers, inference, postprocessing and the final CPU copy.

<details>
<summary>Benchmark details</summary>

[Depth refinement](d_refine/README.md) uses the RGB checkpoint, registered depth and evaluation meshes. Report it as RGB-D.
See [TensorRT results](deploy/README.md#rtx-3090-measurements) for the backend comparison.

ITODD used a custom TIFF loader with grayscale replicated across three channels. We ranked checkpoints using pseudo-labels on test images.

</details>

Use the original [BOP test split and targets](https://bop.felk.cvut.cz/datasets/). Standard inference needs
no training data or meshes. For HB and T-LESS, add `--split test_primesense`.

```bash
YCBV=/path/to/ycbv
python tools/benchmark_bop.py \
  -c configs/race6d/r50vd/race6d_r50vd_ycbv_rgb_bop.yml \
  -r checkpoints/race6d_r50vd_ycbv_rgb_ema.pth \
  --dataset-dir "$YCBV" --cuda-graph -o bop_results/race6drgb_ycbv-test.csv
```

Add `--trt-cache engines/` for [TensorRT FP16](deploy/README.md) or `--depth-refine` for [optional RGB pose refinement](d_refine/README.md).

<details>
<summary>RGB-D inference and local BOP19 scoring</summary>

The YCB-V RGB-D row uses stage 2. Stage 1 ([YAML](configs/race6d/r50vd/race6d_r50vd_ycbv_rgbd_bop.yml) · [Download](https://drive.google.com/open?id=1MKS1zD6eNq0wH8nO6DJnOhF8LuvYD5Qm)) scored 0.804 AR locally.
Both stages use RGB and depth as network inputs. Omit `--cuda-graph` for eager execution.

```bash
python tools/benchmark_bop.py \
  -c configs/race6d/r50vd/race6d_r50vd_ycbv_rgbd_ft_bop.yml \
  -r checkpoints/race6d_r50vd_ycbv_rgbd_ft_ema.pth \
  --dataset-dir "$YCBV" --cuda-graph -o bop_results/race6drgbd_ycbv-test.csv
```

Set `TOOLKIT` and `RENDERER_BUILD` to the absolute paths of the [BOP Toolkit](https://github.com/thodan/bop_toolkit)
and C++ renderer build. Use original evaluation meshes and ground truth. HB and ITODD require server scoring for test AR.

```bash
export BOP_PATH="$(dirname "$YCBV")"
export PYTHONPATH="$TOOLKIT:$RENDERER_BUILD${PYTHONPATH:+:$PYTHONPATH}"
python "$TOOLKIT/scripts/eval_bop19_pose.py" --renderer_type=cpp \
  --results_path="$PWD/bop_results" --eval_path="$PWD/bop_eval_results" \
  --result_filenames=race6drgb_ycbv-test.csv,race6drgbd_ycbv-test.csv
```

</details>

<details>
<summary>SHA-256 checksums</summary>

```text
6fac12b051c3b6056917fafd8fce67c9272bbd59e242662ffe4e2194b8d2e841  lmo_epoch58_ema.pth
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

## Training and evaluation

### Datasets

Follow the [RACE-6D data guide](https://github.com/Yoonwoo-Ha/bop_toolkit/blob/race6d-data/README_RACE6D.md)
to prepare COCO annotations, meshes, keypoints and optional depth. Update the paths in
[the dataset YAML](configs/race6d/r50vd/) if your data is outside `~/Downloads/<dataset>/`.

<details>
<summary>YCB-V training setup and checkpoint differences</summary>

Use a separate training copy for YCB-V objects 19 and 20. Keep the original BOP data for evaluation.

1. Run `sub/process_models.py` on `models/` and `models_eval/` to shift vertices by `-P`.
2. Set `base_folder` in `sub/process_scene_gt.py` and shift poses by `+R @ P` for each split before COCO conversion.
   Keep `need_aligned: False` to avoid a second shift.
3. Build the keypoint cache from the shifted `models_eval/` using `sub/test_kpt.ipynb`.

At inference, `cam_K` and `aligned_offsets` restore translations to the original frame.
Use the training YAML without the `_bop` suffix for training. The benchmark variants disable auxiliary outputs.

RGB-D stage 1 uses depth in meters. Stage 2 clips depth at 2,000 mm, divides by 2,000 and fine-tunes
for six epochs of an 80-epoch FlatCosine schedule.

```bash
python tools/train.py -c configs/race6d/r50vd/race6d_r50vd_ycbv_rgbd_ft.yml \
  -t checkpoints/race6d_r50vd_ycbv_rgbd_ema.pth --use-amp
```

</details>

### Train and evaluate on LM-O

```bash
CFG=configs/race6d/r50vd/race6d_r50vd_lmo_rgb.yml
python tools/train.py -c "$CFG" --use-amp
python tools/train.py -c configs/race6d/r50vd/race6d_r50vd_lmo_rgb_epoch58.yml --test-only -r checkpoints/lmo_epoch58_ema.pth
```

`--test-only` reports COCO box metrics. Enable [per-epoch BOP evaluation](src/solver/README.md)
to compute VSD, MSSD and MSPD and keep the best checkpoints by AR.

<details>
<summary>Distributed training, configuration and deployment</summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master-port=8989 \
  tools/train.py -c "$CFG" --use-amp
python tools/train.py -c "$CFG" -r output/race6d_r50vd_lmo_rgb/last.pth
tensorboard --logdir=output/race6d_r50vd_lmo_rgb/summary/ --port=8989
python tools/export_onnx.py -c "$CFG" -r checkpoint.pth --check
python tools/run_profile.py -c "$CFG"
```

[Configs](configs/race6d/) inherit defaults via `__include__`. Override values with `-u key=value`.
`eval_idx` selects the decoder layer (`-1` for the last). Released checkpoints use `rot_repr: ego`.

For direct inference, call both `model.deploy()` and `postprocessor.deploy()`.
Pass `cam_K` to the postprocessor for egocentric rotations and translations in millimeters
in the original BOP model frame.

</details>

## Acknowledgements

[RT-DETR](https://github.com/lyuwenyu/RT-DETR) · [PyTorch3D](https://github.com/facebookresearch/pytorch3d) ·
[BOP Toolkit](https://github.com/thodan/bop_toolkit) · [RACE-6D data tools](https://github.com/Yoonwoo-Ha/bop_toolkit)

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
