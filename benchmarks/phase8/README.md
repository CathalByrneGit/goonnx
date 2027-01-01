# Phase 8 — first held-out tuning screen

The [transfer and queueing study](transfer/README.md) covers the other five networks, a 512-request ResNet load check and the Phase 9 entry decision.

ResNet was the only model with a faster median on both validation inputs and a nonempty plan. Keep tuning opt-in. The [fixed-policy comparison](policies/README.md) reproduced all 13 choices with a simple rule and tested 1, 4 and 16 concurrent callers. No new search modes are warranted yet.

| Model | Tested / chosen | Median change | p95 change | Calibration |
| --- | ---: | ---: | ---: | ---: |
| [ResNet](resnet.json) | 20 / 13 | −16.65% | −6.10% | 1,968 ms |
| [OCR detection](det.json) | 9 / 2 | −7.58% | +0.03% | 447 ms |
| [MiniLM](minilm.json) | 36 / 2 | +2.32% | +6.77% | 394 ms |

[MobileNet](mobile.json), [OCR recognition](rec.json) and [Silero](silero.json) kept the defaults. Their [timing differences](summary.csv) illustrate noise. Silero showed a 28% median difference with identical kernel choices. These short runs cannot establish tail safety or clear the Phase 8 gate.

ResNet median improved 19.5% and 13.7% on seeds 50 and 51. The estimated calibration payoff is 176 calls using the smaller absolute median saving. Detection improved 16.9% on seed 50 and slowed 2.8% on seed 51. Four Winograd trials failed the intermediate output check and were excluded. MiniLM slowed on both seeds. All retained plans passed whole-model comparisons on both validation inputs.

## Method

One process per pinned network on a shared AMD EPYC 9V74, Go 1.26.1, Linux amd64, one logical CPU and one worker. The library used default build tags. After warmup, calibration used seed 42 and five timing samples per option. Cost includes Tune and WithTuning. Each validation seed received a reference call, a warmup pair and ten alternating timed pairs. Every output was checked against the default runtime. Seeds change values at fixed shapes. The screen does not validate different lengths, worker counts or deployment inputs.

Compute the tuned/default ratio separately for each seed's median and p95, then take the geometric mean across seeds. Pooling raw samples initially suggested a MiniLM gain even though both seeds slowed, so the report gives seeds equal weight. Only report estimated break-even calls when both seeds improve and at least one choice is retained. The comparison uses the current default, pending a best-fixed-policy study.

Run from the repository root with the six [pinned models](../models.sha256), NumPy, Linux taskset and a fresh output directory.

```sh
python3 tools/phase8.py "$INPUTS" "$(mktemp -d)"
```

The JSON files contain the calibration plan, local timing decisions and raw validation pairs. Timing evidence describes this run only. Recalibrate on the target machine.
