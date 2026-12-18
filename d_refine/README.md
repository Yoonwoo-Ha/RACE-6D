# Depth refinement for RGB checkpoints

[DepthRefiner](depth_refine.py) uses a registered depth image to correct the distance of each detected
object along its viewing ray. It preserves the projected origin, rotation, label, box and score.
The RGB network needs no retraining. Report the refined pipeline as **RGB-D** because it uses
depth at inference.

## BOP19 CSV

Add `--depth-refine` to the [RGB benchmark command](../README.md#bop19-inference-benchmark).
The dataset root must contain `models_eval/`, registered depth PNGs and camera depth scales.
Use a separate output filename for refined results. Both PyTorch and [TensorRT](../deploy/README.md) support this flag.

## Try one LM-O frame

Run this Python example from the repository root after [installation](../README.md#installation).
Save the [LM-O epoch-58 EMA](../README.md#bop19-inference-benchmark) under `checkpoints/`.
Set `root` to the BOP dataset with its original `models_eval/` meshes, camera metadata and
aligned RGB and depth images. The standard benchmark runs without this optional step.

```python
import json
import sys
from pathlib import Path

import torch
from d_refine.depth_refine import DepthRefiner

sys.path.insert(0, str(Path("tools").resolve()))
from benchmark_bop import YAMLConfig, Preprocess, decode, load_model, targets

root = Path("/path/to/lmo")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = YAMLConfig("configs/race6d/r50vd/race6d_r50vd_lmo_rgb_epoch58.yml")
model, post = load_model(cfg, "checkpoints/lmo_epoch58_ema.pth", device)
prepare = Preprocess(cfg.yaml_cfg, device)
refine = DepthRefiner(post, root / "models_eval").to(device)

scene, image = targets(root)[0]
folder = root / "test" / f"{scene:06d}"
camera = json.loads((folder / "scene_camera.json").read_text())[str(image)]
K = torch.tensor(camera["cam_K"], dtype=torch.float32, device=device).reshape(1, 3, 3)
rgb = decode(folder / "rgb" / f"{image:06d}.png", 3, torch.uint8)
raw = decode(folder / "depth" / f"{image:06d}.png", 1, torch.uint16)
depth_mm = raw.to(device, torch.float32) * camera["depth_scale"]

with torch.no_grad():
    x, sizes = prepare(rgb, None, None)
    poses = post(model(x), sizes, cam_K=K)
    labels, boxes, scores, rotations, translations = refine(poses, K, depth_mm)
    print("Refined translations (mm)", translations[0])
```

Build the refiner once per checkpoint. It follows the postprocessor's label mapping, including
noncontiguous BOP object IDs. Use both `model.deploy()` and `post.deploy()` when loading manually.
The example's `load_model` calls both.

- Pass camera intrinsics `[B, 3, 3]` and depth `[B, H, W]` at the **original image resolution**.
  Use millimeters and zero for missing depth. Do not use the network's normalized depth channel.
- Use meshes in the original BOP frame. For YCB-V objects 19 and 20, the postprocessor
  reverses the training offset before refinement.
- Keep all tensors on the same device. The example uses eager execution.

## Algorithm

For each prediction scoring at least 0.25, project 3,000 sampled model points with the current pose.
A grid keeps points within 5 mm of the nearest surface in each cell. Discard missing depth and
residuals of 50 mm or more. With at least 15 usable samples, take the median measured minus
predicted depth and scale the translation by `(tz + median) / tz`. Repeat twice.
A prediction with too few samples keeps its current translation.

Override defaults at construction, for example
`DepthRefiner(post, root / "models_eval", score_thr=0.4, iters=1)`.

## RTX 3090 results

AR links to BOP19 server results. These separate paired runs use the same RGB checkpoint per dataset with PyTorch FP32, TF32 and CUDA Graphs at batch size 1.
Timings include preprocessing, transfers, refinement when enabled and the final CPU copy. Image decoding and mesh sampling are excluded.

<table width="100%">
<thead><tr><th width="240">Dataset</th><th width="260">RGB AR</th><th width="300">Refined AR</th><th width="280">RGB (ms)</th><th width="300">Refined (ms)</th></tr></thead>
<tbody>
<tr><td align="center">LM-O</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/43172/">0.683</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/43173/">0.733</a></td><td align="center">8.348</td><td align="center">8.973</td></tr>
<tr><td align="center">YCB-V</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/35704/">0.782</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56634/">0.831</a></td><td align="center">7.935</td><td align="center">8.677</td></tr>
<tr><td align="center">T-LESS</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36223/">0.680</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56632/">0.727</a></td><td align="center">10.750</td><td align="center">11.508</td></tr>
<tr><td align="center">TUD-L</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/35708/">0.802</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56633/">0.893</a></td><td align="center">8.415</td><td align="center">8.931</td></tr>
<tr><td align="center">HB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36204/">0.682</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56629/">0.768</a></td><td align="center">8.397</td><td align="center">9.157</td></tr>
<tr><td align="center">IC-BIN</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36389/">0.597</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56630/">0.656</a></td><td align="center">8.379</td><td align="center">9.118</td></tr>
<tr><td align="center">ITODD</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56675/">0.320</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56676/">0.418</a></td><td align="center">13.804</td><td align="center">15.213</td></tr>
</tbody>
</table>

See [TensorRT FP16 results](../deploy/README.md#rtx-3090-measurements) and [ITODD benchmark notes](../README.md#bop19-inference-benchmark).
