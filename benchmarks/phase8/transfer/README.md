# Fixed-rule transfer and queued inference

Measurements used the runtime at 9b7e4de before the speech-to-text merge. The combined branch was regression-tested separately.

**Keep the rule experimental.** The ResNet result repeated, but the only other applicable model showed mixed changes. No workload-independent scheduling change follows from this screen. The Phase 8 target of a 10% tuning gain over the best fixed policy in two families remains unmet.

## Transfer across models

The [six-model screen](models.csv) applies the [same geometry rule](../policies/README.md) to ungrouped 3×3 convolutions using seed 42. Prefer panels when supported, otherwise use eligible Winograd transforms. The default build ran on Linux amd64 with Go 1.26.1 on a shared AMD EPYC 9V74. Each process used one logical CPU and one worker. Seeds 54 and 55 are fresh synthetic values at the same shapes.

| Model | Changes | Median latency change on seed 54 | Seed 55 |
| --- | --- | ---: | ---: |
| [ResNet](resnet.json) | 7 panels, 6 Winograd | −19.33% | −13.92% |
| [OCR detection](det.json) | 4 panels, 1 Winograd | +1.27% | −6.89% |

[MobileNet](mobile.json), [OCR recognition](rec.json), [MiniLM](minilm.json) and [Silero](silero.json) had no eligible layers. Their comparison fields are blank. Each applicable model ran ten alternating pairs per seed after warmup. All 40 candidate calls matched the default's final outputs within the existing tolerance. This tests neither intermediate accuracy nor different shapes. In particular, the [earlier calibration](../README.md) rejected several other Winograd candidates in OCR detection.

## Phase 9 decision

All six models also ran ten separate profiled calls per seed. The median fraction of wall time outside timed operators ranged from 0.140% on ResNet to 0.875% on Silero. This residual includes instrumentation, dispatch, graph bookkeeping and output assembly. It excludes any shape work, allocations or preparation inside operators. This is a partial measurement of the 15% entry criterion. It provides no positive evidence for compilation, and this study has no deployment-specific cold-start requirement. Defer ahead-of-time compilation unless a targeted profile or startup requirement establishes the case.

## Limiting simultaneous ResNet calls

Four fresh processes used two logical CPUs, GOMAXPROCS=2, one intra-op worker, and the default ResNet model. After one warmup, 16 synchronized callers each ran eight sequential requests with seed 54. A semaphore admitted 16 or 2 calls at once in alternating pair order. Latency starts before admission and ends when inference returns. Throughput includes output checks. All 512 measured outputs passed. The [summary](load.csv) reports each run separately.

| Active limit | Requests/s | p95 including queue (ms) | Median wait (ms) | Allocated MB/request |
| --- | ---: | ---: | ---: | ---: |
| [16](load0.json) | 15.69 | 1183 | <0.01 | 5.16 |
| [2](load1.json) | 15.08 | 1202 | 900 | 0.52 |
| [2](load2.json) | 15.18 | 1084 | 899 | 0.52 |
| [16](load3.json) | 15.38 | 1268 | <0.01 | 5.76 |

The two-slot limit reduced Go allocation traffic by about 90% in these short runs. TotalAlloc includes initial pool growth, so this does not establish a steady-state memory reduction or a peak RSS improvement. Queueing consumed about 900 ms at the median. Throughput decreased slightly in both pairs, and p95 improved in only one. Choose a cap only against an explicit memory or latency budget. This closed-loop load has no external arrival process and is not a soak test.

## Reproduction

Run from the repository root with the [pinned models](../../models.sha256), NumPy, Linux taskset and at least two available CPUs. The runner creates a new results directory.

```sh
out=$(mktemp -d)/study
python3 tools/phase8_transfer.py "$INPUTS" "$out"
python3 tools/phase8_transfer_report.py "$out"
```
