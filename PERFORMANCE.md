# CPU inference measurements

Baseline `11e70e5` and optimized `b67b11d` were built with Go 1.26.1 on Linux amd64. The host exposed an AMD EPYC 9V74 CPU with AVX2 and AVX-512. Each comparison used one intra-op worker, default kernels and warm inputs. No tuning plan was loaded. Both binaries ran in turn for five rounds. Each cell reports the median of the five CLI medians. Wall-clock times varied on this shared host.

| Workload | Iterations per round | Baseline | Optimized | Ratio |
|---|---:|---:|---:|---:|
| MatMul, 1×768 by 768×768 | 150 | 241 µs | 44 µs | 5.48× |
| Conv, 64 input and 96 output channels, 64×64, 3×3 | 15 | 15.387 ms | 8.900 ms | 1.73× |
| Microsoft Attention, 128 tokens, width 256, 4 heads | 15 | 9.668 ms | 2.881 ms | 3.36× |
| LSTM, 64 steps, batch 1, hidden size 256 | 15 | 20.135 ms | 3.749 ms | 5.37× |
| Repository bidirectional LSTM fixture | 200 | 60 µs | 49 µs | 1.22× |
| PP-OCRv4 recognition, 1×3×48×320 | 7 | 122.847 ms | 83.182 ms | 1.48× |
| PP-OCRv4 detection, 1×3×320×320 | 7 | 154.093 ms | 95.720 ms | 1.61× |

The first four workloads are single-operator graphs. The final two are complete networks. These measurements exclude model loading, preprocessing and file I/O. Inputs are seeded numerical arrays, so the results measure inference latency and numerical agreement. No OCR task accuracy or physical ARM performance was measured.

## Reproduce the comparisons

Build the CLI from each revision with the same Go compiler. For the generated models, use the validation script from this branch. Python is only needed for independent reference generation. The tested versions were NumPy 2.6.0, ONNX 1.24.0 and ONNX Runtime 1.32.0.

```sh
go build -o ./bin/goonnx ./cmd/goonnx
python3 tools/check_inference.py ./bin/goonnx ./reference-models
./bin/goonnx -threads 1 bench reference-models/MatMul.onnx -i reference-models/MatMul.npy -n 150
./bin/goonnx -threads 1 bench testdata/rnn/lstm_bi.onnx -i testdata/rnn/lstm_bi_X.npy -n 200
```

The script requires a fresh output directory and retains the models and inputs. It compares nine generated graphs including INT4 and four integer operators. The four integer outputs agreed exactly. Maximum absolute error across the generated floating-point cases was below 3e-7. The baseline can benchmark the FP32 cases but lacks the new quantized operators.

For OCR we used the [RapidOCR PP-OCRv4 exports](https://huggingface.co/SWHL/RapidOCR/tree/main/PP-OCRv4), with `ch_PP-OCRv4_rec_infer.onnx` and `ch_PP-OCRv4_det_infer.onnx`. Generate each input using `numpy.random.default_rng(42).uniform(-1, 1, shape).astype("float32")` with the shapes in the table. Use the first ONNX Runtime output as the reference. The optimized FP32 outputs differed by at most 3.1e-6 absolute on these inputs.

To exercise the repository reference test, set `OCRKIT_MODEL_rec` and `OCRKIT_MODEL_det` to the ONNX paths. Set `OCRKIT_REF_DIR` to a directory containing `rec_in.npy`, `rec_out.npy`, `det_in.npy` and `det_out.npy`, then run `go test -run TestReference -v`.

## WebAssembly

The [WebAssembly SIMD kernel notes](benchmarks/WASM.md) cover speed and accuracy in WebAssembly, with and without `GOEXPERIMENT=simd`. The [SmolLM2 chat notes](benchmarks/smol/Q4CHAT.md) give the chat model's speed, natively and in the browser, on one thread. The [speech notes](benchmarks/transcribe/README.md) give Cohere Transcribe 2 Nano's speed and the many-row 4-bit matmul that cut its encoder from 29.9 s to 2.75 s for 10 s of audio.
