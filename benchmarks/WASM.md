# WebAssembly SIMD kernel

The [packed INT4 study](phase10/portable/README.md) covers the SIMD decoder path for SmolLM2 and Transcribe.

goonnx builds for WebAssembly (`GOOS=js GOARCH=wasm`) with no changes. Without help, matrix multiplication there uses the portable Go kernel. `kernel_wasm.go` adds a 4×16 GEMM micro-kernel written with Go's experimental `simd/archsimd` package. It is compiled only when all three hold:

- the target is WebAssembly,
- the build sets `GOEXPERIMENT=simd`,
- the `purego` tag is not set.

Every other build is unchanged. `goonnx.SIMD()` reports `"wasm simd128"` when the kernel is in use.

## Why it matches the portable kernel exactly

WebAssembly SIMD has no fused multiply-add. The kernel multiplies, then adds, lane by lane, in the same order as `kern4x16Go` and `kern4x16StoreGo`. Each lane therefore rounds the same way as the scalar loop, and the results are identical bit for bit. `TestWasmKernelMatchesPortable` checks this for inner sizes 1, 2, 7, 64 and 257. It uses strides wider than the block, and checks that values outside the block are untouched.

This differs from the amd64 and arm64 kernels, which use FMA and so round differently from the portable kernel.

## Speed

These are the medians of 7 runs in milliseconds, all on one thread. They were measured in Node 22 with Go 1.27.5 on a shared 2-CPU cloud machine. "Development" is the `perf/cpu-inference` branch at `5183432`.

| Model | `main` | `main` + SIMD | development | development + SIMD |
| --- | ---: | ---: | ---: | ---: |
| MNIST digit | 2.1 | 1.3 | 1.6 | 1.2 |
| PP-OCRv3 text recogniser, 1×3×48×320 | 771 | 317 | 742 | 281 |
| SqueezeNet, 224×224 | 420 | 173 | 366 | 157 |
| PP-OCRv3 detector, 320×320 | 557 | 299 | 608 | 241 |

The kernel takes roughly 55–60% off the time of convolution-heavy networks. Without SIMD, the two branches are mostly within run-to-run noise, because the development branch's new kernels are for amd64 and arm64.

These are speeds in one WebAssembly runtime on one thread. Don't compare them with native builds or other runtimes.

## Accuracy

SIMD and portable builds had the same largest absolute difference from ONNX Runtime:

- 3.9e-6 or less on the last three models;
- 7e-4 on the digit model, whose raw scores are much larger.

The text recogniser read a rendered "Hello goonnx 2027" exactly.

## Robustness

- Empty files, cut-off files, files that aren't ONNX, wrong shapes and wrong types all gave clear errors.
- Of 3,000 copies of the digit model with one bit flipped, 7 caused a Go panic. With one thread, every operator runs on the calling goroutine, so the caller can recover from these. The browser demo does this.

## Reproduce

```sh
make test-wasm                       # kernel and package tests, with and without SIMD
GOOS=js GOARCH=wasm GOEXPERIMENT=simd go build -o goonnx.wasm ./cmd/goonnx
```

`make test-wasm` runs the test binaries with Go's `go_js_wasm_exec` under Node. It clears the environment first, because that runner fails when the environment is large.

## Open questions

- `simd/archsimd` is experimental. If its API changes, the kernel can stop building. The fallback is to build without `GOEXPERIMENT=simd`, at about half the speed.
- The numbers come from Node only, not from a real browser or phone.
