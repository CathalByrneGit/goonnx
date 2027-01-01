# Phase 6 follow-up on Silero VAD

The [initial cross-engine comparison](../COMPETITIVE.md) identified two expensive operations inside Silero's If branches. Scalar matrix multiplication and transposition together accounted for 71% of sampled CPU time. The follow-up compares the previous goonnx revision `a0fb416` with `30c9ea4` using the same model and host in paired rounds.

## What changed

- Weight preparation visits both branches of If, including nested branches. It shares one cache budget and reuses identical packed panels. Silero's decoder can now use its constant Gemm matrices without transposing them on every frame.
- For ungrouped 1-D convolutions with fewer than 16 output positions, eligible SIMD kernels multiply patches across output channels. This keeps the vector lanes busy on short inputs. The last channel panel is zero-padded. The bias and fused steps see only real channels. The regular path remains available for dynamic weights, wider outputs and generic builds.
- Preparing these weights uses storage and load time even if a branch or short input is never used. The existing 128 MiB preparation budget applies. Warm-call allocated bytes measure allocation traffic, not retained memory.

## Repeated-frame timing

Median of eight process medians, one worker pinned to CPU 0 on a shared AMD EPYC 9V74, Go 1.26.1. Each process runs one initial call, three warmups and 200 measured calls. Engine order rotates. The same 576-sample, 16 kHz synthetic input and zero state are reused in every call. The [raw measurements](silero-paired.jsonl) include setup time, timing samples and output checks. P95 pools 1,600 calls per engine.

| Runtime | Median µs | P95 µs | Load ms | Allocated bytes per Go call |
|---|---:|---:|---:|---:|
| goonnx before | 1,526.9 | 4,556.6 | 11.07 | 596,656 |
| goonnx after | 134.3 | 664.7 | 11.36 | 74,880 |
| ONNX Runtime 1.32.0 | 110.6 | 749.0 | 34.01 | — |
| OpenVINO 2026.5.1 | 288.7 | 1,626.1 | 197.78 | — |

The ratio of Go medians was 11.37×. The new implementation was faster in every pair, with individual ratios of 8.27–14.29×. Go allocated 87.4% fewer bytes per call. Median load time increased by 0.29 ms. The new Go median was 1.21× ORT latency. The other engines used Python bindings, so the small inter-engine difference merits a native comparison. Long tails and cloud scheduling noise limit precision. These measurements do not establish streaming throughput, production tail latency or general performance across speech models.

## Stateful accuracy

The state test runs both sample rates concurrently against one immutable Go model. It includes silence, tones, seeded noise, level changes and four milliseconds of input context. Each runtime carries its own state forward independently. Every frame checks the score and all 256 state elements with absolute tolerance 1e-5 plus relative tolerance 1e-4.

| Rate | Frames | Max score error | Max state error |
|---|---:|---:|---:|
| 8 kHz | 96 | 1.07e-6 | 1.91e-5 |
| 16 kHz | 96 | 2.63e-6 | 1.62e-5 |

Both sequences passed, including under the Go race detector. These synthetic checks measure numerical agreement. Speech detection quality still requires annotated audio.

## Reproduction

Use the [benchmark dependencies and input directory](../COMPETITIVE.md#reproduction-on-linux). Run from the repository root with a fresh output filename and an unused worktree path.

```sh
root="$PWD"
git worktree add --detach ../goonnx-before a0fb416
mkdir -p bin
(cd ../goonnx-before && go build -o "$root/bin/before" ./tools/benchworker)
go build -o bin/after ./tools/benchworker
python3 tools/check_stream.py bench-inputs/silero.onnx
python3 tools/compare.py bin/after bench-inputs paired.jsonl silero --baseline bin/before --rounds 8 --runs 200
```

The worker binaries must use the same toolchain. Each JSONL row stores the previous Go measurements as `baseline` and current measurements as `go`.
