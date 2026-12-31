# goonnx

A pure-Go ONNX inference runtime and CLI. It has no cgo and no `libonnxruntime`, so it builds as a single static binary for Linux, macOS and Windows on amd64 and arm64.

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

- **Loader:** a hand-written protobuf decoder for `onnx.proto`, so no generated code is needed. It supports external data and fp16/fp64/int weights.
- **Optimiser:** constant folding, Conv+BatchNorm folding, and conv epilogue fusion (per-channel affine chains plus Relu/HardSwish/Sigmoid/HardSigmoid/LeakyRelu/Clip).
- **Memory:** intermediate tensors are recycled through a buffer pool as soon as nothing can read them, so a run allocates little beyond its outputs. Free buffers are kept for later runs up to 512 MB; `goonnx.SetBufferPoolLimit` changes that (0 turns it off).
- **Kernels:** packed-panel SGEMM with AVX2/FMA on amd64, NEON on arm64 (Go assembly), and a portable Go fallback (`-tags purego` forces it). Small batches use SIMD matrix-vector kernels. Eligible convolutions with horizontal stride 1 lower patches directly into 16-column panels. Other shapes use blocked im2col or dedicated depthwise and pointwise paths.
- **Operators (89):** Conv, ConvTranspose, MatMul, Gemm, LSTM, GRU, RNN (bidirectional, sequence lengths, peepholes), DepthToSpace, pooling, Resize, Softmax, LayerNorm, reductions, the usual elementwise and shape ops, and more. Run `goonnx ops` for the full list.

Correctness is checked against onnxruntime (`ref_test.go`, `rnn_test.go`, `ops_test.go`; max abs diff about 1e-5). Speed is roughly 140 GFLOPS GEMM on 4 AVX2 cores and about 16 GFLOPS with the generic kernel.

**Limitations:** fp32 compute only (int/bool tensors are supported for shape logic), 1-D/2-D convolutions, no control-flow ops (If/Loop/Scan), and no quantised ops (QLinear*) yet.

## Inference performance

Loading a graph prepares shared panels for constant FP32 MatMul, Gemm and attention weights with at least 4096 elements and a multiple of 16 output columns. The panels and cached recurrent transposes share a 128 MiB budget per graph, separate from the temporary buffer pool and the existing Gemm transpose fallback. This trades load time and resident memory for faster repeated runs. Dynamic weights still work without preparation.

On SIMD CPUs, Microsoft Attention processes 16 queries together when sequence length is at least 64 and both sequence length and head width are multiples of 16. Scratch space per active head includes two packed matrices of sequence length times head width and a strip of 16 score rows. Other shapes use the row-wise path. Fused multiply-add can change the last bits of FP32 results.

Run the warm inference benchmarks with one and four Go workers using

```sh
go test -run '^$' -bench BenchmarkInference -benchmem -cpu 1,4 -count 5
```

The MatMul benchmarks include fused bias and graph execution. Convolution and attention time the operators directly. Model setup and weight preparation are outside the timed loops.

## Licence

MIT, see [LICENSE](LICENSE).
