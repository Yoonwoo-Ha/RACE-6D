"""Benchmark batch-one RACE6D inference and write BOP19 localization results."""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.io import decode_png, read_file
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import YAMLConfig
from src.zoo.race6d.cuda_graph import CUDAGraphRunner


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True, help="Matching RACE6D inference YAML")
    parser.add_argument(
        "-r", "--resume", required=True, type=Path, help="Checkpoint with ema.module or model"
    )
    parser.add_argument(
        "--dataset-dir", required=True, type=Path, help="BOP dataset root containing test_targets_bop19.json"
    )
    parser.add_argument(
        "--split", default="test", help="Image directory under the dataset root (default: test)"
    )
    parser.add_argument(
        "-o", "--output", required=True, type=Path, help="Destination METHOD_DATASET-test.csv"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing CSV after a successful run"
    )
    parser.add_argument("-d", "--device", default="cuda", help="cuda, cuda:N or cpu")
    parser.add_argument(
        "--cuda-graph", action="store_true", help="Require CUDA graph capture instead of eager execution"
    )
    parser.add_argument(
        "--warmup", type=int, default=100, help="Number of synthetic warm-up frames (default: 100)"
    )
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if args.output.suffix != ".csv":
        parser.error("--output must end in .csv")
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists. Pass --overwrite to replace it.")
    return args


def targets(root):
    # BOP lists objects separately. Infer once per image without using target labels.
    with (root / "test_targets_bop19.json").open() as f:
        ids = {(int(t["scene_id"]), int(t["im_id"])) for t in json.load(f)}
    if not ids:
        raise ValueError("No BOP19 target images found")
    return sorted(ids)


def load_model(cfg, checkpoint, device):
    settings = cfg.yaml_cfg
    backbone = settings[settings["RACE6D"]["backbone"]]
    backbone["pretrained"] = False
    settings["coco_path"] = None
    settings["RACE6DTransformer_DQE"]["vis_enc"] = False
    settings["RACE6DPostProcessor"].update(vis_enc=False, remap_mscoco_category=True)
    category = ROOT / settings["category_file"]
    if not category.is_file():
        raise FileNotFoundError(category)
    settings["category_file"] = str(category)

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "ema" not in ckpt and "model" not in ckpt:
        raise ValueError(f"{checkpoint}: expected a RACE6D checkpoint with ema.module or model")
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    # Disabling COCO geometry avoids loading training meshes and keypoint caches.
    # Only these training buffers are absent from the inference model.
    for key in ("keypoints_3d", "diameters", "points_3d", "sym_rotations", "sym_counts"):
        state.pop("decoder." + key, None)
    model = cfg.model
    model.load_state_dict(state, strict=True)
    return model.deploy().to(device), cfg.postprocessor.deploy().to(device)


class Preprocess:
    def __init__(self, settings, device):
        self.device = device
        self.size = tuple(settings["eval_spatial_size"])
        backbone = settings[settings["RACE6D"]["backbone"]]
        self.channels = backbone.get("in_chans", 3)
        if self.channels not in (3, 4):
            raise ValueError("Expected an RGB or RGB-D backbone")
        dataset = settings["val_dataloader"]["dataset"]
        norm = dataset.get("depth_norm", "clip_zmax")
        if norm not in ("meters", "clip_zmax"):
            raise ValueError(f"Unsupported depth normalization: {norm}")
        self.clip = norm == "clip_zmax"
        self.z_max = float(dataset.get("depth_z_max_mm", 2000.0))
        # Tensor divisors preserve the CPU preprocessing rounding on CUDA.
        self.rgb_divisor = torch.tensor(255.0, device=device)
        self.depth_divisor = torch.tensor(self.z_max if self.clip else 1000.0, device=device)

    def __call__(self, rgb, depth, scale):
        h, w = rgb.shape[-2:]
        if (h, w) != self.size:
            # Match the PIL bilinear resize used by the original inference pipeline.
            rgb = F.pil_to_tensor(F.resize(F.to_pil_image(rgb), list(self.size)))
        x = torch.empty((1, self.channels, *self.size), dtype=torch.float32, device=self.device)
        torch.div(rgb.to(self.device, non_blocking=True), self.rgb_divisor, out=x[0, :3])
        if depth is not None:
            mm = depth.to(self.device, non_blocking=True).mul(float(scale))
            if self.clip:
                mm.clamp_(max=self.z_max)
            mm.div_(self.depth_divisor)
            if mm.shape[-2:] != self.size:
                mm = F.resize(mm, list(self.size), InterpolationMode.NEAREST)
            x[0, 3].copy_(mm[0])
        return x, torch.tensor([[w, h]], device=self.device)


def decode(path, channels, dtype):
    image = decode_png(read_file(str(path)))
    if image.shape[0] != channels or image.dtype != dtype:
        raise ValueError(
            f"Expected {channels} channel(s) of {dtype} in {path}, got {image.shape} {image.dtype}"
        )
    return image


def setup_inference(model, post, prep, args):
    device = prep.device
    h, w = prep.size
    x = torch.zeros((1, prep.channels, h, w), device=device)
    sizes = torch.tensor([[w, h]], device=device)
    k = torch.tensor([[[1000.0, 0.0, w / 2], [0.0, 1000.0, h / 2], [0.0, 0.0, 1.0]]], device=device)

    def infer(images, sizes, cam_K):
        return post(model(images), sizes, cam_K=cam_K)

    for _ in range(args.warmup):
        infer(x, sizes, k)
    if args.cuda_graph:
        infer = CUDAGraphRunner(model, post, x, sizes, k)
        if infer.graph is None:
            raise RuntimeError(f"CUDA graph capture failed: {infer.capture_error}")
        for _ in range(10):
            infer(x, sizes, k)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return infer


def poses_to_cpu(predictions):
    labels, _, scores, rotations, translations = predictions
    # Keep all top-k estimates. Use the same descending order for tied scores as the reference.
    idx = torch.argsort(scores[0], descending=True)
    poses = torch.cat(
        (
            labels[0, idx, None].float(),
            scores[0, idx, None],
            rotations[0, idx].reshape(-1, 9),
            translations[0, idx],
        ),
        dim=1,
    )
    return poses.cpu().numpy()


def benchmark(args, image_ids, prep, infer, stream):
    elapsed = []
    last_scene = None
    for scene, image in image_ids:
        folder = args.dataset_dir / args.split / f"{scene:06d}"
        if scene != last_scene:
            with (folder / "scene_camera.json").open() as f:
                cameras = json.load(f)
            last_scene = scene
        camera = cameras.get(str(image), {})
        required = ("cam_K", "depth_scale") if prep.channels == 4 else ("cam_K",)
        for key in required:
            if key not in camera:
                raise ValueError(f"{folder / 'scene_camera.json'}: missing {key} for image {image}")
        filename = f"{image:06d}.png"
        rgb = decode(folder / "rgb" / filename, 3, torch.uint8)
        depth = None
        if prep.channels == 4:
            depth = decode(folder / "depth" / filename, 1, torch.uint16)

        start = time.perf_counter()
        k = torch.tensor(camera["cam_K"], dtype=torch.float32).reshape(1, 3, 3)
        scale = camera["depth_scale"] if depth is not None else None
        x, sizes = prep(rgb, depth, scale)
        rows = poses_to_cpu(infer(x, sizes, k.to(prep.device)))
        seconds = time.perf_counter() - start

        if not len(rows) or not np.isfinite(rows).all():
            raise ValueError(f"Empty or non-finite poses at scene {scene}, image {image}")
        elapsed.append(seconds)
        for row in rows:
            rotation = " ".join(f"{v:.8f}" for v in row[2:11])
            translation = " ".join(f"{v:.2f}" for v in row[11:14])
            stream.write(
                f"{scene},{image},{int(row[0])},{row[1]:.8f},{rotation},{translation},{seconds:.6f}\n"
            )
    return np.asarray(elapsed) * 1000


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use -d cpu without --cuda-graph for CPU inference.")
        torch.cuda.set_device(device.index if device.index is not None else 0)
    elif args.cuda_graph or device.type != "cpu":
        raise ValueError("Use a CUDA device for --cuda-graph, or CPU for eager inference")
    torch.set_float32_matmul_precision("high")
    ids = targets(args.dataset_dir)
    cfg = YAMLConfig(args.config)
    model, post = load_model(cfg, args.resume, device)
    prep = Preprocess(cfg.yaml_cfg, device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, CUDA {torch.version.cuda}, {hardware}"
    )
    print(
        f"{len(ids)} images, batch 1, {prep.channels} channels, {prep.size}, FP32, "
        f"matmul precision {torch.get_float32_matmul_precision()}, warm-up {args.warmup}"
    )
    infer = setup_inference(model, post, prep, args)
    print("CUDA graph" if args.cuda_graph else "Eager")

    # Never publish a partial result if a required frame is missing or inference fails.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / args.output.name
        with path.open("w", encoding="utf-8") as stream:
            ms = benchmark(args, ids, prep, infer, stream)
        path.replace(args.output)
    print(
        f"{args.output} | {len(ms)} images | mean {ms.mean():.3f} ms | median {np.median(ms):.3f} ms | "
        f"P95 {np.percentile(ms, 95):.3f} ms | {1000 / ms.mean():.1f} FPS"
    )


if __name__ == "__main__":
    main()
