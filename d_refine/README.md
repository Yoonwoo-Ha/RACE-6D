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

Paired runs on BOP19 test images with RGB checkpoints, batch 1, CUDA Graphs,
FP32 with TF32. Times include preprocessing, depth transfer and scaling when enabled,
postprocessing and the final CPU copy. Mesh sampling and image decoding are excluded.
AR is from local BOP19 evaluation except for HB and ITODD, where the links point to BOP server scores.

| Dataset | RGB AR | Refined AR | RGB (ms) | Refined (ms) |
|---|---:|---:|---:|---:|
| LM-O | 0.683 | 0.733 | 8.348 | 8.973 |
| YCB-V | 0.782 | 0.831 | 7.935 | 8.678 |
| T-LESS | 0.680 | 0.727 | 10.750 | 11.508 |
| TUD-L | 0.802 | 0.893 | 8.415 | 8.931 |
| IC-BIN | 0.597 | 0.656 | 8.379 | 9.118 |
| HB | [0.682](https://bop.felk.cvut.cz/sub_info/36204/) | [0.768](https://bop.felk.cvut.cz/sub_info/56629/) | 8.397 | 9.157 |
| ITODD | [0.320](https://bop.felk.cvut.cz/sub_info/56675/) | [0.418](https://bop.felk.cvut.cz/sub_info/56676/) | 13.804 | 15.213 |

See the [ITODD checkpoint and evaluation notes](../README.md#bop19-inference-benchmark).
LM-O uses the same epoch-58 EMA for both runs. See [TensorRT FP16 results](../deploy/README.md#rtx-3090-measurements).
