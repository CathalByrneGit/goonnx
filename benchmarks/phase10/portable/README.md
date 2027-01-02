# Packed INT4 on WebAssembly and ARM64

The one-row packed decoder path uses SIMD for complete 32- and 64-element dot products. The scalar implementation handles other widths, pure Go and ordinary WebAssembly builds. No model conversion is needed.

## WebAssembly

The demo's Go 1.27 SIMD build widens packed bytes to 16-bit lanes. Shifting and masking places each nibble in its own byte. The kernel widens those bytes to FP32, multiplies and adds in the portable four-accumulator order.

[Isolated measurements](wasm.csv) on Node v24.22.3 with Go 1.27.5 show median time per dot product falling from 52.43 to 21.95 ns for 32 elements and from 97.45 to 27.94 ns for 64. Each method used four 250 ms benchmark targets in the same process.

[Decoder replays](paired.jsonl) used two alternating pairs against 078be4c, both built with GOEXPERIMENT=simd. Each process replayed SmolLM2 followed by Cohere Transcribe 2 Nano. All greedy choices matched the stored ONNX Runtime references. The before and after fingerprints of all logits and final present tensors matched for each model.

| Model | First pair median ms/token | Second pair median ms/token | Paired speedup |
| --- | ---: | ---: | ---: |
| SmolLM2 | 259.83 → 157.61 | 272.78 → 190.99 | 1.53× |
| Transcribe | 146.04 → 74.38 | 150.34 → 64.50 | 2.14× |

Speedup is the geometric mean of the two within-pair ratios. Each process timed 15 chat and 24 speech single-token calls. This excludes prompt processing, speech encoding, model loading and user interface time. These short Node runs on a shared x86 host with unpinned scheduling are preliminary. Other build checks overlapped part of the second pair. Browser and device measurements remain open.

## ARM64

NEON interleaves low and high nibbles, widens them and converts them to FP32. The Go compiler emits fused multiply-add for the scalar ARM64 loop. The assembly uses four fused updates in the same order, followed by two pairwise additions. Separate multiplies and adds initially failed the rounding regression test.

QEMU 10.0.13 running a Linux ARM64 Go 1.26.1 test binary passed TestNibbleDotOrder, TestLowBit and TestSmolPackedINT4. These checks cover unaligned inputs, all packed byte values, irregular lengths, special values and explicit and implicit zero points. Measure speed on physical ARM64 before drawing performance conclusions.

## Reproduction

Run from the repository root with Go 1.27, Node and the pinned demo fixtures. Run the ARM64 tests on a native machine or use QEMU for functional checks.

```sh
GOOS=js GOARCH=wasm GOEXPERIMENT=simd go test -c -o /tmp/int4.wasm .
env -i PATH="$PATH" HOME="$HOME" "$(go env GOROOT)/lib/wasm/go_js_wasm_exec" /tmp/int4.wasm -test.run 'TestNibbleDotOrder|TestLowBit|TestSmolPackedINT4|TestWasmKernelMatchesPortable' -test.bench BenchmarkNibbleDot -test.benchtime 250ms -test.count 4
sh benchmarks/phase10/portable/replay.sh > /tmp/wasm-paired.jsonl
GOOS=linux GOARCH=arm64 go test -c -o /tmp/int4arm .
qemu-aarch64 /tmp/int4arm -test.run 'TestNibbleDotOrder|TestLowBit|TestSmolPackedINT4'
```
