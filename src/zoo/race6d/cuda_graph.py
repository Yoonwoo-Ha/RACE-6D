"""Optional CUDA graph for fixed-shape, batch-one RACE6D inference."""

import torch


def capture_forward(forward, device, warmup):
    """Capture a callable that owns fixed CUDA input buffers. Keep those buffers alive for replay."""
    with torch.cuda.device(device):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = forward()
    return graph, outputs


class CUDAGraphRunner:
    """Capture the deployed model and postprocessor once for a single CUDA stream.

    After loading weights and placing both modules on the target GPU, use:
        run = CUDAGraphRunner(model.deploy(), postprocessor.deploy(), x, sizes, cam_K)
        labels, boxes, scores, rotations, translations = run(x, sizes, cam_K)

    Each call updates all three inputs. Consume or clone outputs before the next
    replay, which reuses their storage. Keep weights and evaluation settings fixed.
    Unsupported inputs or failed capture use eager inference (see capture_error).
    """

    @torch.no_grad()
    def __init__(self, model, postprocessor, images, sizes, cam_K):
        if model.training or not postprocessor.deploy_mode:
            raise ValueError("Call model.deploy() and postprocessor.deploy() first")
        self.model = model
        self.postprocessor = postprocessor
        self.graph = None
        self.capture_error = None
        inputs = (images, sizes, cam_K)
        if (
            not images.is_cuda
            or images.shape[0] != 1
            or cam_K is None
            or any(x.device != images.device for x in inputs)
        ):
            self.capture_error = "Expected a single image, sizes and cam_K on one CUDA device"
            return

        with torch.cuda.device(images.device):
            self.inputs = tuple(x.clone() for x in inputs)
            try:
                graph, self.outputs = capture_forward(lambda: self._forward(*self.inputs), images.device, 20)
            except RuntimeError as exc:
                self.capture_error = str(exc)
            else:
                self.graph = graph

    def _forward(self, images, sizes, cam_K):
        return self.postprocessor(self.model(images), sizes, cam_K=cam_K)

    @torch.no_grad()
    def __call__(self, images, sizes, cam_K):
        inputs = (images, sizes, cam_K)
        if (
            self.graph is None
            or cam_K is None
            or any(
                x.shape != buf.shape or x.dtype != buf.dtype or x.device != buf.device
                for x, buf in zip(inputs, self.inputs)
            )
        ):
            return self._forward(*inputs)
        for buf, x in zip(self.inputs, inputs):
            buf.copy_(x, non_blocking=True)
        self.graph.replay()
        return self.outputs
