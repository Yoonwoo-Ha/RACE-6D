"""Optional batch-one TensorRT backend for the deployed RACE-6D network."""

import hashlib
import io
from pathlib import Path
import tempfile

import torch

OUTPUTS = ("pred_logits", "pred_boxes", "pred_rotations", "pred_translations")


class _Export(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        outputs = self.model(images)
        return tuple(outputs[key] for key in OUTPUTS)


def _build(trt, logger, onnx):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT failed to parse ONNX\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed. See the TensorRT log above.")
    return bytes(plan)


def _restore_rotations(rotations):
    # FP16 accumulation can leave the predicted basis slightly non-orthogonal.
    first, second, _ = rotations.unflatten(-1, (3, 3)).unbind(-2)
    first = torch.nn.functional.normalize(first, dim=-1)
    third = torch.nn.functional.normalize(torch.linalg.cross(first, second), dim=-1)
    return torch.stack((first, torch.linalg.cross(third, first), third), dim=-2).flatten(-2)


class TensorRTModel:
    """Run on one CUDA stream. The next call reuses the output buffers."""

    @torch.no_grad()
    def __init__(self, model, example, cache_dir):
        try:
            import onnx  # noqa: F401
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError("Install the optional dependencies listed in deploy/README.md") from exc
        if not trt.__version__.startswith("10."):
            raise RuntimeError("This FP16 backend requires TensorRT 10.x")
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        self.runtime = trt.Runtime(self.logger)
        self.device = example.device
        self.shape = example.shape

        # Hash the exported network (including weights) so a cache can be shared across datasets.
        buffer = io.BytesIO()
        torch.onnx.export(
            _Export(model).eval(),
            example,
            buffer,
            opset_version=17,
            dynamo=False,
            input_names=["images"],
            output_names=list(OUTPUTS),
        )
        data = buffer.getvalue()
        gpu = torch.cuda.get_device_properties(self.device)
        key = hashlib.sha256(data)
        key.update(str((gpu.name, gpu.major, gpu.minor, trt.__version__, "fp16-v1")).encode())
        cache = Path(cache_dir).expanduser()
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / (key.hexdigest() + ".plan")
        if path.exists():
            print(f"Loading TensorRT engine {path}")
            plan = path.read_bytes()
        else:
            print(f"Building TensorRT engine {path}", flush=True)
            plan = _build(trt, self.logger, data)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                pending = Path(tmp) / path.name
                pending.write_bytes(plan)
                pending.replace(path)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError(f"Cannot load {path}. Remove the cached plan and rebuild.")
        self.context = self.engine.create_execution_context()
        self.outputs = {}
        for name in OUTPUTS:
            shape = tuple(self.engine.get_tensor_shape(name))
            if self.engine.get_tensor_dtype(name) != trt.float32 or any(d <= 0 for d in shape):
                raise RuntimeError(f"Unexpected TensorRT output {name} with shape {shape}")
            out = torch.empty(shape, device=self.device, dtype=torch.float32)
            if not self.context.set_tensor_address(name, out.data_ptr()):
                raise RuntimeError(f"Cannot bind TensorRT output {name}")
            self.outputs[name] = out

    def __call__(self, images):
        if (
            images.shape != self.shape
            or images.device != self.device
            or images.dtype != torch.float32
            or not images.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous float32 {self.shape} on {self.device}")
        if not self.context.set_tensor_address("images", images.data_ptr()):
            raise RuntimeError("Cannot bind TensorRT input")
        stream = torch.cuda.current_stream(self.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return dict(self.outputs, pred_rotations=_restore_rotations(self.outputs["pred_rotations"]))
