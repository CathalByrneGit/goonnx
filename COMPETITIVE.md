# CPU comparison with ONNX Runtime and OpenVINO

**Recommendation** — continue with targeted CPU work and independent replication. ONNX Runtime (ORT) and OpenVINO ran all six complete networks faster than goonnx in this test. The previous [speedups over goonnx itself](PERFORMANCE.md) remain useful, but a general performance parity claim would be premature.

[Detailed results](benchmarks/RESULTS.md) · [Raw samples](benchmarks/cpu.jsonl) · [Conditional roadmap](ROADMAP.md)

## Follow-up

The [Phase 6 Silero comparison](benchmarks/SILERO.md) measures a later implementation. Its median dropped from 1,526.9 to 134.3 µs in paired runs. The table below preserves the initial baseline. Do not mix the separate runs to recompute the aggregate.

The [MobileNetV2 follow-up](benchmarks/MOBILE.md) reduced median latency from 59.75 to 32.55 ms across eight paired rounds.

## Complete networks

Warm median latency in milliseconds on one logical CPU. The final column divides goonnx latency by ORT latency. Lower is better.

| Network and input | goonnx | ORT | OpenVINO | Go / ORT |
|---|---:|---:|---:|---:|
| ResNet-18, 224×224 | 122.77 | 57.58 | 55.74 | 2.13× |
| MiniLM-L6-v2, 64 tokens | 58.01 | 24.07 | 27.11 | 2.41× |
| PP-OCRv4 recognition, 48×320 | 78.31 | 32.11 | 24.01 | 2.44× |
| PP-OCRv4 detection, 320×320 | 95.20 | 36.74 | 35.12 | 2.59× |
| MobileNetV2, 224×224 | 55.79 | 12.94 | 14.08 | 4.31× |
| Silero VAD, 576 samples at 16 kHz | 1.780 | 0.102 | 0.148 | 17.43× |

Using the roadmap's equal weight for each of vision, OCR, embeddings and speech gives an exploratory geometric mean of **4.23× ORT latency**. Speech contributes one quarter of the log score from a single short frame. Its 17.43× ratio amounts to about 1.68 ms of absolute difference. Treat the table as more informative than the aggregate.

## What to try next

1. **Speech** — the initial Silero run failed on reflection padding. Revision `f95da5a` added that support before the comparison. A separate 1,800-call Go CPU profile on the same input found 39.7% of flat samples in scalar `gemmTile` and 30.9% in `transpose2D` called by `opGemm`. The top-level operator profile only shows If. Inspect small convolution output widths and prepare constant Gemm weights inside branches. Test the changes separately with carried state. The profile suggests hypotheses, not a predicted speedup.
2. **Vision and OCR** — sampled Conv shares were 98% of MobileNetV2, 89% of ResNet-18, 78% of recognition and 80% of detection. Instrument direct depthwise, pointwise and general convolution by shape before selecting another kernel. The isolated 3×3 convolution gap was only 1.71×. One convolution shape is a poor proxy for a complete network.
3. **Embeddings** — MiniLM spent about 48% in MatMul and 27% in Erf. Measure an exact fused GELU pass and intermediate memory traffic. Its process peak was 244 MiB versus 187 MiB for ORT. Check how much memory is retained by original and prepared weights.
4. **Quantized inference** — on two tiny integer matrix cases, goonnx measured about 4 µs versus 5–6 µs for ORT. The difference is comparable to binding overhead. Both integer convolution cases took over three times as long as ORT. Verify with a native ORT caller and complete INT8 models before claiming an advantage.

## Scope and limitations

- Runtime revision `f95da5a`, Go 1.26.1, Linux amd64, AVX2/FMA, AMD EPYC 9V74 cloud host. The process affinity mask was restricted to logical CPU 0. The container had a two-CPU quota. This was shared hardware, with no control over clock frequency or noisy neighbors.
- Each engine ran in a separate process with one requested worker, sequential invocations, batch one and default optimizations. No goonnx tuning plan was loaded. ORT 1.32.0 used CPUExecutionProvider. OpenVINO 2026.5.1 used CPU, one stream and an FP32 inference precision hint. FP32 was used where specified by the graph. The Python drivers used Python 3.12.14 and NumPy 2.6.0.
- Three fresh launches per engine and model rotated engine order. Each measured session/model creation, first inference, three untimed warm-ups, then 15 timed calls for each network and each larger operator, or 100 for MatMul and the five low-bit cases. Total 2,205 timed calls per engine. The summary uses medians of round medians. P95 pools all calls, including outliers. The reported throughput is serial, with no concurrent clients.
- Timers exclude CLI startup, imports, input preparation, output file writes and reference comparison. Go uses the library directly. ORT and OpenVINO use Python APIs, including output conversion or copies. Load includes runtime-specific model parsing, initialization and compilation. File cache effects are uncontrolled. Peak RSS is Linux process high-water memory through execution, including runtime libraries. It cannot isolate tensor memory. Go allocation counters include outputs and runtime activity.
- All three launches of all 15 cases produced matching final outputs against ORT under the checks below. Each launch checks the last timed output for every output position. Integer values must match exactly. Floating-point comparisons use absolute tolerance 1e-5 plus relative tolerance 1e-4. Shape and finite-value checks are mandatory. Maximum absolute deviation for goonnx was 1.002e-5 rounded up. Values are compared after loading NPY files, with no requirement for identical integer storage widths.
- Each workload used one deterministic synthetic input. MiniLM uses generated token IDs. Silero reuses zero state each call. There are no text labels, speech sequences or image annotations. This is a latency and numerical comparison. It establishes neither task accuracy nor ARM or multi-worker performance.

## Reproduction on Linux

Use a fresh directory, a Go compiler and a Python environment with the benchmark-only dependencies. Run from the repository root. The optional model downloads are subject to their respective licenses. Weights are not stored in this repository.

```sh
python3 -m pip install numpy==2.6.0 onnx==1.24.0 onnxruntime==1.32.0 openvino==2026.5.1
go build -o bin/goonnx ./cmd/goonnx
go build -o bin/benchworker ./tools/benchworker
python3 tools/check_inference.py ./bin/goonnx bench-inputs
zoo=https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification
curl -fL "$zoo/mobilenet/model/mobilenetv2-12.onnx" -o bench-inputs/mobile.onnx
curl -fL "$zoo/resnet/model/resnet18-v1-7.onnx" -o bench-inputs/resnet.onnx
curl -fL https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx -o bench-inputs/minilm.onnx
curl -fL https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx -o bench-inputs/silero.onnx
ocr=https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4
curl -fL "$ocr/ch_PP-OCRv4_det_infer.onnx" -o bench-inputs/det.onnx
curl -fL "$ocr/ch_PP-OCRv4_rec_infer.onnx" -o bench-inputs/rec.onnx
(cd bench-inputs && sha256sum -c ../benchmarks/models.sha256)
python3 tools/compare_test.py
python3 tools/compare.py ./bin/benchworker bench-inputs trial.jsonl \
  mobile resnet minilm rec det silero MatMul Conv Attention LSTM \
  MatMulInteger QLinearMatMul ConvInteger QLinearConv MatMulNBits
python3 tools/summarize.py trial.jsonl > trial.md
```

The checksums identify the measured files even if upstream model URLs change. The harness writes a new JSONL file and preserves engine errors for inspection. Use a fresh filename for each trial. The summary expects three rounds. For separate CPU profiles, the Go worker accepts `-cpuprofile FILE`, followed by the model path and a directory containing `in0.npy`, `in1.npy`, etc. in model order. It writes outputs there as `go0.npy`, etc. Keep profiling separate from latency measurement.
