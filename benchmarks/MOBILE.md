# Phase 6 MobileNetV2 follow-up

MobileNetV2 took **45.5% less time** by median warm latency. The new Go worker won all eight paired rounds. It still took 2.51 times as long as ONNX Runtime. These measurements apply to one synthetic 224×224 input on a shared AMD EPYC 9V74.

| Engine | Median of round medians (ms) | Pooled p95 (ms) |
| --- | ---: | ---: |
| goonnx e6cfab8 | 59.75 | 95.26 |
| goonnx optimized | 32.55 | 67.90 |
| ONNX Runtime 1.32.0 | 12.96 | 26.75 |
| OpenVINO 2026.5.1 | 12.57 | 19.75 |

[Raw results](mobile-paired.jsonl) cover eight rotating process orders with 20 timed calls per process, one worker pinned to CPU 0, Go 1.26.1 and Python bindings for the reference engines. Optimized round medians ranged from 23.47 to 50.52 ms. Host variability warrants repeating on dedicated hardware before making latency guarantees.

## Implementation and checks

Depthwise convolution including postprocessing accounted for 45.53% of sampled CPU time before the change. The new AVX2 path computes eight outputs at a time for eligible 3×3 filters. Each worker reuses a padded channel buffer. Zero and nonfinite weights use the existing loop, which skips zero products and out-of-bounds inputs. A second fast path combines bias and Clip in one pass. The timing measures both changes together.

All [18 comparisons](mobile-accuracy.csv) passed against ONNX Runtime. The maximum absolute error matched the previous Go worker in every case. These synthetic checks measure numerical agreement. Task accuracy on labeled data remains open. The timing and reference checks used the optimized build immediately before adding a guard for inputs shorter than three padded rows in 640717e. None of the tested shapes required that guard.

## Reproduction

Use the [Linux benchmark setup](../COMPETITIVE.md#reproduction-on-linux) and fresh output paths.

```sh
root="$PWD"
mkdir -p bin
git worktree add --detach ../goonnx-before e6cfab8
(cd ../goonnx-before && go build -buildvcs=false -o "$root/bin/before" ./tools/benchworker)
go build -buildvcs=false -o bin/after ./tools/benchworker
python3 tools/compare.py bin/after bench-inputs paired.jsonl mobile --baseline bin/before --rounds 8 --runs 20
for seed in 42 43 44; do
  python3 tools/compare.py bin/after bench-inputs "check-$seed.jsonl" mobile resnet rec det minilm silero --baseline bin/before --rounds 1 --runs 5 --seed "$seed"
done
```

## Final build cross-check

[Four more paired rounds](mobile-crosscheck.jsonl) alternated the previous worker (b7) and 640717e (final7) on CPU 0 with seed 42. Each process measured eight calls, or 100 for Silero. Median of process medians in milliseconds follows.

| Network | Previous | Final |
| --- | ---: | ---: |
| MobileNetV2 | 68.13 | 34.72 |
| ResNet-18 | 125.50 | 117.32 |
| OCR recognition | 69.71 | 67.33 |
| OCR detection | 122.56 | 115.08 |
| MiniLM | 56.24 | 55.17 |
| Silero | 0.154 | 0.143 |

Only MobileNetV2 improved in every pair. The other five networks had mixed results. These samples cannot rule out small regressions.

A 75-call MobileNetV2 profile of the final worker showed 27.09% cumulative CPU time in the depthwise loop. The largest flat sample share was 36.25% in kern4x16StoreAVX, followed by 13.15% in runtime.memmove. Trace the callers and matrix shapes across all four workload families before changing the shared matrix kernel.
