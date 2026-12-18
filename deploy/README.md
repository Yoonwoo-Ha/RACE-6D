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
- For PyTorch, omit `--trt-cache engines/`. For eager execution, also omit `--cuda-graph`.

## Engine and timing

The benchmark exports a fixed batch-one ONNX network in memory on each invocation.
The first run builds a local TensorRT plan with FP16 enabled. Subsequent runs reuse
plans keyed by the exported network including weights, GPU model, compute capability
and TensorRT version. Use a trusted local cache. Delete the matching plan to force a rebuild.

TensorRT runs the backbone, encoder and decoder. GPU postprocessing restores an
orthonormal rotation basis after FP16 inference. The CUDA graph includes normalization,
network execution, pose postprocessing, optional depth refinement, sorting and packing.
All configured candidates are retained. Only scene and image IDs are read from the target list.

Timing starts after image decoding and ends when all poses are available on the CPU.
It includes CPU resizing when needed and both directions of data transfer. Setup,
export, engine building, mesh sampling, warm-up and CSV serialization are excluded.

## RTX 3090 measurements

AR links to BOP19 server results. Mean latency and TensorRT P95 are in milliseconds per image on the RTX 3090.
PyTorch used the original CUDA graph and TensorRT used the expanded graph. Both now use the expanded graph with `--cuda-graph`.

<table width="100%">
<thead><tr><th width="170">Dataset</th><th width="190">Input</th><th width="170">PyTorch<br>AR</th><th width="140">TRT<br>AR</th><th width="170">PyTorch<br>ms</th><th width="140">TRT<br>ms</th><th width="140">TRT<br>P95</th><th width="160">Speedup</th></tr></thead>
<tbody>
<tr><td align="center">LM-O</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/43172/">0.683</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56680/">0.683</a></td><td align="center">8.348</td><td align="center">2.142</td><td align="center">2.173</td><td align="center">3.90×</td></tr>
<tr><td align="center">LM-O</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/43173/">0.733</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56689/">0.732</a></td><td align="center">8.973</td><td align="center">2.725</td><td align="center">2.850</td><td align="center">3.29×</td></tr>
<tr><td align="center">YCB-V</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/35704/">0.782</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56683/">0.782</a></td><td align="center">7.936</td><td align="center">2.136</td><td align="center">2.240</td><td align="center">3.72×</td></tr>
<tr><td align="center">YCB-V</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56634/">0.831</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56685/">0.831</a></td><td align="center">8.677</td><td align="center">2.878</td><td align="center">2.960</td><td align="center">3.02×</td></tr>
<tr><td align="center">YCB-V</td><td align="center">RGB-D</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/42984/">0.836</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56692/">0.835</a></td><td align="center">8.543</td><td align="center">2.336</td><td align="center">2.389</td><td align="center">3.66×</td></tr>
<tr><td align="center">T-LESS</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36223/">0.680</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56681/">0.680</a></td><td align="center">10.762</td><td align="center">4.669</td><td align="center">4.899</td><td align="center">2.30×</td></tr>
<tr><td align="center">T-LESS</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56632/">0.727</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56690/">0.727</a></td><td align="center">11.508</td><td align="center">5.440</td><td align="center">5.803</td><td align="center">2.12×</td></tr>
<tr><td align="center">T-LESS</td><td align="center">RGB-D</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36203/">0.755</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56691/">0.753</a></td><td align="center">10.846</td><td align="center">4.959</td><td align="center">5.816</td><td align="center">2.19×</td></tr>
<tr><td align="center">TUD-L</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/35708/">0.802</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56682/">0.801</a></td><td align="center">8.413</td><td align="center">2.151</td><td align="center">2.222</td><td align="center">3.91×</td></tr>
<tr><td align="center">TUD-L</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56633/">0.893</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56684/">0.892</a></td><td align="center">8.931</td><td align="center">2.684</td><td align="center">2.782</td><td align="center">3.33×</td></tr>
<tr><td align="center">HB</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36204/">0.682</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56677/">0.682</a></td><td align="center">8.400</td><td align="center">2.132</td><td align="center">2.172</td><td align="center">3.94×</td></tr>
<tr><td align="center">HB</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56629/">0.768</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56686/">0.768</a></td><td align="center">9.157</td><td align="center">2.867</td><td align="center">2.955</td><td align="center">3.19×</td></tr>
<tr><td align="center">IC-BIN</td><td align="center">RGB</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/36389/">0.597</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56678/">0.598</a></td><td align="center">8.386</td><td align="center">2.121</td><td align="center">2.163</td><td align="center">3.95×</td></tr>
<tr><td align="center">IC-BIN</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56630/">0.656</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56687/">0.656</a></td><td align="center">9.118</td><td align="center">2.835</td><td align="center">2.882</td><td align="center">3.22×</td></tr>
<tr><td align="center">ITODD</td><td align="center">RGB<br>(gray)</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56675/">0.320</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56679/">0.320</a></td><td align="center">13.804</td><td align="center">6.913</td><td align="center">7.138</td><td align="center">2.00×</td></tr>
<tr><td align="center">ITODD</td><td align="center">RGB +<br>D&nbsp;refine</td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56676/">0.418</a></td><td align="center"><a href="https://bop.felk.cvut.cz/sub_info/56688/">0.418</a></td><td align="center">15.213</td><td align="center">8.149</td><td align="center">8.380</td><td align="center">1.87×</td></tr>
</tbody>
</table>

YCB-V RGB-D uses stage 2. See the [benchmark notes](../README.md#bop19-inference-benchmark) for ITODD.

<details>
<summary>YCB-V RGB-D stage 1 · local evaluation</summary>

PyTorch achieved 0.80421 AR at 8.445 ms. TensorRT achieved 0.80407 AR at 2.384 ms (P95 2.479 ms, 3.54× speedup).

</details>
