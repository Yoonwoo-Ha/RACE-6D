# TensorRT FP16 deployment

Start with the [standard installation](../README.md#installation) and a [released checkpoint](../README.md#bop19-inference-benchmark).
The PyTorch benchmark runs without TensorRT or ONNX.

## Run YCB-V

Tested on Linux with Python 3.10, PyTorch 2.7.0+cu128, TensorRT 10.15.1.29
and a driver compatible with the CUDA 13 TensorRT package. Run from the repository root.

```bash
python -m pip install -r deploy/requirements.txt
YCBV=/path/to/ycbv
python tools/benchmark_bop.py \
  -c configs/race6d/r50vd/race6d_r50vd_ycbv_rgb_bop.yml \
  -r checkpoints/race6d_r50vd_ycbv_rgb_ema.pth \
  --dataset-dir "$YCBV" --cuda-graph --trt-cache engines/ \
  -o bop_results/TRTRGB_ycbv-test.csv
```

- For RGB-D, use the matching four-channel configuration and weights. For
  [depth refinement](../d_refine/README.md), keep the RGB model and add `--depth-refine`.
- For HB and T-LESS, add `--split test_primesense`. Capture requires one source resolution per run.
- For PyTorch, omit `--trt-cache`. Omit both flags for eager execution.

## Engine and timing

The benchmark exports a fixed batch-one ONNX network in memory on each invocation.
The first run builds a local TensorRT plan with FP16 enabled. Subsequent runs reuse
plans keyed by the exported network including weights, GPU model, compute capability
and TensorRT version. Use a trusted local cache. Delete the matching plan to force a rebuild.

TensorRT runs the backbone, encoder and decoder. GPU postprocessing restores an
orthonormal rotation basis after FP16 inference. The CUDA graph includes normalization,
network execution, pose postprocessing, optional depth refinement, sorting and packing.
All configured candidates are retained. Only image IDs are read from the target list.

Timing starts after image decoding and ends when all poses are available on the CPU.
It includes CPU resizing when needed and both directions of data transfer. Setup,
export, engine building, mesh sampling, warm-up and CSV serialization are excluded.

## RTX 3090 measurements

Each row compares the same checkpoint on the same BOP19 test images, one pass per backend.
The PyTorch baseline used the original CUDA graph. TensorRT used the expanded graph.
Times are milliseconds per image. P95 is the TensorRT 95th percentile.
AR is scored locally with the BOP Toolkit and C++ renderer. HB and ITODD scores come from the linked BOP submissions.
See the [benchmark notes](../README.md#bop19-inference-benchmark) for LM-O epoch 58 and ITODD epoch 29.

| Dataset | Input | PyTorch AR | TRT AR | PyTorch ms | TRT ms | TRT P95 | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| LM-O | RGB | 0.68328 | 0.68326 | 8.348 | 2.142 | 2.173 | 3.90× |
| YCB-V | RGB | 0.78170 | 0.78158 | 7.936 | 2.136 | 2.240 | 3.72× |
| YCB-V | RGB-D (stage 2) | 0.83556 | 0.83524 | 8.543 | 2.336 | 2.389 | 3.66× |
| YCB-V | RGB-D (stage 1) | 0.80421 | 0.80407 | 8.445 | 2.384 | 2.479 | 3.54× |
| T-LESS | RGB | 0.67990 | 0.68002 | 10.762 | 4.669 | 4.899 | 2.30× |
| T-LESS | RGB-D | 0.75455 | 0.75330 | 10.846 | 4.959 | 5.816 | 2.19× |
| TUD-L | RGB | 0.80172 | 0.80055 | 8.413 | 2.151 | 2.222 | 3.91× |
| HB | RGB | [0.682](https://bop.felk.cvut.cz/sub_info/36204/) | [0.682](https://bop.felk.cvut.cz/sub_info/56677/) | 8.400 | 2.132 | 2.172 | 3.94× |
| ITODD | RGB | [0.320](https://bop.felk.cvut.cz/sub_info/56675/) | [0.320](https://bop.felk.cvut.cz/sub_info/56679/) | 13.804 | 6.913 | 7.138 | 2.00× |
| IC-BIN | RGB | 0.59725 | 0.59756 | 8.386 | 2.121 | 2.163 | 3.95× |
| LM-O | RGB + depth refinement | 0.73259 | 0.73244 | 8.973 | 2.725 | 2.850 | 3.29× |
| YCB-V | RGB + depth refinement | 0.83093 | 0.83087 | 8.678 | 2.878 | 2.960 | 3.02× |
| T-LESS | RGB + depth refinement | 0.72709 | 0.72715 | 11.508 | 5.440 | 5.803 | 2.12× |
| TUD-L | RGB + depth refinement | 0.89269 | 0.89174 | 8.931 | 2.684 | 2.782 | 3.33× |
| HB | RGB + depth refinement | [0.768](https://bop.felk.cvut.cz/sub_info/56629/) | [0.768](https://bop.felk.cvut.cz/sub_info/56686/) | 9.157 | 2.867 | 2.955 | 3.19× |
| ITODD | RGB + depth refinement | [0.418](https://bop.felk.cvut.cz/sub_info/56676/) | [0.418](https://bop.felk.cvut.cz/sub_info/56688/) | 15.213 | 8.149 | 8.380 | 1.87× |
| IC-BIN | RGB + depth refinement | 0.65560 | 0.65568 | 9.118 | 2.835 | 2.882 | 3.22× |
