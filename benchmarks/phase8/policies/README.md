# ResNet fixed policies and concurrent inference

**Keep tuning opt-in.** A shape rule reproduced all 13 choices in the [saved plan](../resnet.json) without measuring individual kernels. This rule was designed after seeing the plan. Evaluate it on independent models before changing defaults. The Phase 8 requirement of a 10% gain over the best fixed policy in two families remains open.

## Fixed policies

The [runner](../../../phase8_policy_test.go) uses the pinned ResNet and two fresh synthetic inputs (seeds 52 and 53). For eligible ungrouped 3×3 convolutions, panels forces panel lowering where supported (7 nodes), Winograd uses all 13 eligible transforms, and hybrid prefers panels with Winograd on the remaining 6 nodes. Other nodes retain defaults. The saved plan used seed 42. Every measured output passed the runtime's equivalence check against the default on its own input.

| Policy | First run median change | Reversed order median change |
| --- | ---: | ---: |
| Panels | −12.22% | −12.23% |
| Winograd | +2.27% | +2.22% |
| Hybrid | −7.41% | −13.10% |
| Saved plan | −17.98% | −12.64% |

Each run used a fresh process on one logical CPU. Each seed had a warmup cycle and 15 measured cycles with rotating order. The second run reversed the four alternatives during preparation and timing. Ratios compare per-seed medians to default, combined by geometric mean. The hybrid and saved plan have identical choices, so their 10.57 percentage point gap in the first run shows how misleading a single ranking can be. The gap shrank to 0.46 points in the second run. Panels improved both inputs in both orders. Winograd alone slowed seed 53 twice.

[First timings](fixed.json) · [First summary](fixed.csv) · [Reversed timings](reverse.json) · [Reversed summary](reverse.csv)

## Concurrent callers

One default model shared by all callers, with two logical CPUs, GOMAXPROCS=2 and a two-CPU quota. The thread setting limits intra-op parallelism per call. All callers share the same scheduler. Four rounds alternate worker order. Each configuration runs 16 requests per round after a single warmup, with a synchronized start. Each caller runs 16 divided by the caller count requests sequentially. Every result was checked against a serial reference. Throughput includes output checks. Individual Run times exclude checks.

| Callers | Workers per call | Requests/s | Median ms | p95 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 11.59 | 81.44 | 110.01 |
| 1 | 2 | 15.35 | 65.04 | 78.26 |
| 4 | 1 | 16.68 | 242.45 | 278.23 |
| 4 | 2 | 16.02 | 243.12 | 356.90 |
| 16 | 1 | 15.24 | 865.72 | 1258.01 |
| 16 | 2 | 16.42 | 866.53 | 969.00 |

Two workers helped one caller. At four callers, one worker had slightly higher throughput and lower p95. Sixteen callers increased waiting time substantially for similar throughput. These are short bursts on a shared host. The 16-caller case is one wave per round. Allocation counters include pool growth shared across configurations, so comparisons are order-dependent. Measure sustained traffic with separate processes and bounded concurrency before adopting a scheduler policy.

[Load timings](load.json) · [Load summary](load.csv)

## Reproduction

Linux amd64, AMD EPYC 9V74, Go 1.26.1, AVX2+FMA. The fixed study requires the saved plan's CPU and runtime key. Set INPUTS to the directory containing the pinned resnet.onnx. Choose available CPUs in the taskset commands.

```sh
export GOONNX_POLICY=$(mktemp -d)
ln -s "$(realpath "$INPUTS/resnet.onnx")" "$GOONNX_POLICY/resnet.onnx"
PYTHONPATH=tools python3 - <<'PY'
from compare import inputs
import os, numpy as np
from pathlib import Path
w = Path(os.environ["GOONNX_POLICY"])
for seed in (52, 53):
    np.save(w / f"{seed}.npy", inputs(w, "resnet", seed)[0])
PY
go test -c -o "$GOONNX_POLICY/test" .
for order in 0 1; do
  GOONNX_REVERSE=$order GOMAXPROCS=1 taskset -c 0 "$GOONNX_POLICY/test" -test.run '^TestPhase8Policies$' -test.v
done
GOMAXPROCS=2 taskset -c 0,1 "$GOONNX_POLICY/test" -test.run '^TestPhase8Policies$' -test.v
python3 tools/phase8_policy.py "$GOONNX_POLICY"
```
