# goonnx

[CPU comparisons](COMPETITIVE.md) · [Development roadmap](ROADMAP.md)

A pure-Go ONNX inference runtime and CLI. It has no cgo and no `libonnxruntime`, so it builds as a single static binary for Linux, macOS and Windows on amd64 and arm64.

**[Try it in your browser](https://cathalbyrnegit.github.io/goonnx/)**: draw a digit, read a line of text, load your own model, chat with SmolLM2, a 135M-parameter language model, or turn speech into text with Cohere Transcribe 2 Nano. Both models are downloaded from Hugging Face; nothing is uploaded. The speech section was inspired by Robert Wittams's [Earshot](https://robert.wittams.com/posts/earshot/), whose 4-bit conversion of the model it uses.

```sh
go install github.com/CathalByrneGit/goonnx/cmd/goonnx@latest
```

```sh
goonnx info  model.onnx                                     # inputs, outputs, operators, compatibility
goonnx run   model.onnx -i x=image.png -norm imagenet -o out/   # writes outputs as .npy
goonnx run   model.onnx -i x=input.npy -profile
goonnx bench model.onnx -i x=random:1x3x640x640 -n 20
goonnx ops                                                  # supported operators
```

## Library

```sh
go get github.com/CathalByrneGit/goonnx
```

```go
m, err := goonnx.LoadFile("model.onnx")      // parse, constant-fold, fuse
out, err := m.Run(map[string]*goonnx.Tensor{"x": goonnx.FromFloats(data, 1, 3, 224, 224)})
info, _ := goonnx.InspectFile("model.onnx")  // check operator support before loading
```

A loaded `Model` is immutable and safe to call `Run` on from several goroutines.

## How it works

- **Loader:** a hand-written protobuf decoder for `onnx.proto`, so no generated code is needed. It supports external data and FP16, BF16, FP64 and integer weights. External initializer files must be regular files within the model directory. See the [loading benchmarks](benchmarks/external/README.md).
- **Optimiser:** constant folding, Conv+BatchNorm folding, and conv epilogue fusion (per-channel affine chains plus Relu/HardSwish/Sigmoid/HardSigmoid/LeakyRelu/Clip).
- **Memory:** intermediate tensors are recycled through a buffer pool as soon as nothing can read them, so a run allocates little beyond its outputs. Free buffers are kept for later runs up to 512 MB; `goonnx.SetBufferPoolLimit` changes that (0 turns it off).
- **Kernels:** packed-panel SGEMM with AVX2/FMA on amd64, NEON on arm64 (Go assembly), and a portable Go fallback (`-tags purego` forces it). WebAssembly builds with `GOEXPERIMENT=simd` use a 128-bit SIMD kernel that matches the portable one bit for bit ([notes](benchmarks/WASM.md)). Small batches use SIMD matrix-vector kernels. Eligible convolutions with horizontal stride 1 lower patches directly into 16-column panels. Other shapes use blocked im2col or dedicated depthwise and pointwise paths.
- **Operators** include Conv, ConvTranspose, MatMul, Gemm, LSTM, GRU, RNN (bidirectional, sequence lengths, peepholes), DepthToSpace, pooling, Resize, Softmax, LayerNorm, reductions, the usual elementwise and shape ops, and more. Run `goonnx ops` for the full list.

The test suite includes stored ONNX Runtime references, concurrent model calls and comparisons between accelerated and portable implementations. Convolution supports one or two spatial dimensions. Control flow includes If. Loop and Scan remain unsupported.

## CPU tuning

Use a representative input, especially when masks, dynamic shapes or activation sparsity affect latency.

```sh
goonnx tune model.onnx -i x=input.npy -n 7 -plan cpu.json
goonnx bench model.onnx -i x=input.npy -n 30 -plan cpu.json
goonnx run model.onnx -i x=input.npy -plan cpu.json -o results
```

The CLI samples worker counts up to GOMAXPROCS. Set `-threads N` before the command to fix the count. The tuner times applicable kernels on observed intermediate tensors. It checks outputs against the original execution, requires a median improvement of at least 5% per candidate and repeats a whole-model comparison before saving. A plan with no kernel overrides still records the selected thread count. Timing noise can influence the result, so benchmark both ways on your target machine.

The default plan path for `tune` is `model.onnx.goonnx.json`. Choose a fresh file for each run. Plans are loaded explicitly with `-plan`. They are specific to model contents, input dimensions, runtime, CPU architecture, SIMD kernel and worker configuration. Linux also checks the CPU model when available. Regenerate profiles after hardware or runtime changes. Use trusted profiles and check accuracy on held-out data before deployment. Validation covers the supplied inputs only.

Library callers can use `plan, err := m.Tune(feeds, 7)` followed by `optimized, err := m.WithTuning(plan, feeds)`. The library uses the current thread count. Both methods leave the original model unchanged. A tuned model falls back to default kernels for new input shapes or a changed worker budget. Plan.Trials records local timing and rejection decisions. Plan.Rejection explains a whole-model rejection. See the [held-out tuning screen](benchmarks/phase8/README.md). The plan can be stored with `encoding/json`.

## Numeric formats

- FP32 is the default. AVX2, AVX-512, VNNI, BF16 and ARM dot products are gated by CPU capabilities. Go 1.26 amd64 builds with `GOEXPERIMENT=simd` use the experimental archsimd path for contiguous scaling.
- MatMulInteger and QLinearMatMul accept a rank-two weight matrix and vector or batched left operand. ConvInteger and QLinearConv support grouped 1-D and 2-D convolution. Integer kernels use 8-bit operands and 32-bit accumulation. Activation and output scales and zero points are scalar. Weight parameters may be scalar or per output channel. The output zero point or output declaration must identify the signedness for QLinear operators. QDQ graphs keep their existing floating-point path.
- BF16 initializers and casts use FP32 storage. MatMul with a declared rank-two BF16 constant weight rounds the input and result to BF16 and uses FP32 accumulation. Other operators still compute in FP32.
- Microsoft MatMulNBits supports four-bit weights, power-of-two block sizes of at least 16, packed or floating zero points and optional bias. Group index remapping is unsupported. The tuner can compare a subset-sum lookup kernel against direct nibble decoding. Eligible constant weights retain [compact byte storage](benchmarks/compact/README.md). Graph outputs, mixed layouts and graphs with If retain the ordinary tensor representation.
- The tuner can try Winograd F(2×2, 3×3) for ungrouped unit-stride, unit-dilation convolutions with constant weights. This changes rounding and has a separate 128 MiB transformed-weight budget. Default execution uses the regular convolution paths.

## Inference performance

Loading a graph prepares shared panels for constant FP32 MatMul, Gemm and attention weights with at least 4096 elements and a multiple of 16 output columns. The panels, additional integer and BF16 weight copies, and cached recurrent projections share a 128 MiB budget per graph, separate from the temporary buffer pool and the existing Gemm transpose fallback. This trades load time and resident memory for faster repeated runs. Dynamic weights still work without preparation.

Standard ONNX [Attention](benchmarks/GQA.md) supports FP32 multi-head, grouped-query and multi-query attention from opset 23, with separate Q, K and V inputs and optional growing caches.

Microsoft Attention supports [causal decoding with explicit past and present tensors](benchmarks/KV.md). Pass the previous present output as past on the next call. Run preserves the input cache. For fixed-capacity exports, RunWithKVCache can append directly to an exclusive caller-owned input.

For growing Microsoft GroupQueryAttention caches, `RunConsumingKVCache` can reuse spare capacity in private past tensors. It may overwrite their contents. Discard the old tensors even on error and continue only with returned presents. Use `Run` for shared prefixes. See the [SmolLM2 allocation study](benchmarks/phase7/smolchat/README.md#growing-cache-allocations).

On SIMD CPUs, bidirectional Microsoft Attention without prior tokens processes 16 queries together when sequence length is at least 64 and both sequence length and head width are multiples of 16. Scratch space per active head includes two packed matrices of sequence length times head width and a strip of 16 score rows. Other shapes use the row-wise path. Fused multiply-add can change the last bits of FP32 results.

Run the warm inference benchmarks with one and four Go workers using

```sh
go test -run '^$' -bench BenchmarkInference -benchmem -cpu 1,4 -count 5
```

The MatMul benchmarks include fused bias and graph execution. Convolution and attention time the operators directly. Model setup and weight preparation are outside the timed loops.

[Benchmark results and reproduction instructions](PERFORMANCE.md) cover the default kernels and ONNX Runtime comparisons.

## WebAssembly

goonnx builds for WebAssembly with no changes. Go's experimental SIMD package adds a 128-bit matrix kernel that gives the same results as the portable one, bit for bit, at roughly twice the speed:

```sh
GOOS=js GOARCH=wasm GOEXPERIMENT=simd go build -o goonnx.wasm ./cmd/goonnx
make test-wasm   # the package tests under Node, with and without SIMD
```

The [browser demo](demo/) runs goonnx in a Web Worker. Build it with `demo/models/fetch.sh` then `make demo`, which writes static files to `bin/site`. `make demo-e2e` runs its browser tests. [WebAssembly notes](benchmarks/WASM.md) cover speed and accuracy.

## Licence

MIT, see [LICENSE](LICENSE).
