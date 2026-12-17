"""CPU checks for the BOP19 benchmark. No checkpoint or external dataset required."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_bop import Preprocess, benchmark, targets


def make_preprocessor(depth_norm="clip_zmax"):
    settings = {
        "RACE6D": {"backbone": "PResNet_depth"},
        "PResNet_depth": {"in_chans": 4},
        "eval_spatial_size": [2, 2],
        "val_dataloader": {"dataset": {"depth_norm": depth_norm}},
    }
    return Preprocess(settings, torch.device("cpu"))


class TestBenchmark(unittest.TestCase):
    def test_depth_units_and_clipping(self):
        rgb = torch.zeros((3, 2, 2), dtype=torch.uint8)
        depth = torch.tensor([[[0, 10000], [20000, 30000]]], dtype=torch.uint16)
        for mode, expected in [("meters", [0, 1, 2, 3]), ("clip_zmax", [0, 0.5, 1, 1])]:
            x, _ = make_preprocessor(mode)(rgb, depth, 0.1)
            self.assertEqual(x[0, 3].flatten().tolist(), expected)

    def test_one_inference_and_one_time_per_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "test/000048"
            (scene / "rgb").mkdir(parents=True)
            (scene / "depth").mkdir()
            objects = [{"scene_id": 48, "im_id": 1, "obj_id": i} for i in (1, 2)]
            (root / "test_targets_bop19.json").write_text(json.dumps(objects))
            camera = {"cam_K": [500, 0, 2, 0, 500, 1, 0, 0, 1], "depth_scale": 0.1}
            (scene / "scene_camera.json").write_text(json.dumps({"1": camera}))
            Image.new("RGB", (4, 2), (255, 0, 0)).save(scene / "rgb/000001.png")
            Image.fromarray(np.full((2, 4), 10000, dtype=np.uint16)).save(scene / "depth/000001.png")
            calls = []

            def predict(x, sizes, k):
                calls.append(sizes.tolist())
                self.assertEqual(x[0, :, 0, 0].tolist(), [1, 0, 0, 0.5])
                self.assertEqual(k.flatten().tolist(), camera["cam_K"])
                labels = torch.tensor([[4, 3]])
                scores = torch.tensor([[0.25, 0.75]])
                rotations = torch.eye(3).expand(1, 2, 3, 3)
                translations = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
                return labels, None, scores, rotations, translations

            stream = io.StringIO()
            args = SimpleNamespace(dataset_dir=root, split="test")
            ms = benchmark(args, targets(root), make_preprocessor(), predict, stream)
            self.assertEqual(calls, [[[4, 2]]])
            first, second = [line.split(",") for line in stream.getvalue().splitlines()]
            self.assertEqual(first[:4], ["48", "1", "3", "0.75000000"])
            self.assertEqual(first[5], "4.00 5.00 6.00")
            self.assertEqual(second[2], "4")
            self.assertEqual(first[6], second[6])
            self.assertEqual(first[6], f"{ms[0] / 1000:.6f}")
            with self.assertRaisesRegex(ValueError, "scene_camera.json.*cam_K.*image 2"):
                benchmark(args, [(48, 2)], make_preprocessor(), predict, stream)
