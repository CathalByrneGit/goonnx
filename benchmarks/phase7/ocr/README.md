# OCR tail latency follow-up

The [12-call family screen](../balanced/README.md) measured a 7.6% p95 increase against a0fb416. That increase did not repeat in the [40-call comparison](paired.jsonl). Each worker now provided 240 warm observations per model across six alternating process pairs. Both studies used seed 42, one logical CPU and the same frozen model hashes. All 12 output comparisons passed. Recognition outputs matched exactly and detection differed by at most 2.24e-8.

| Candidate against a0fb416 | Warm median change | p95 change |
| --- | ---: | ---: |
| Recognition | −12.8% | −9.4% |
| Detection | −8.4% | −14.4% |
| OCR family | −10.7% | −11.9% |

The [one-sided 95% upper limit](frozen.csv) on the family p95 change was −8.5% using the [paired bootstrap](../README.md). The sign changed between runs on shared hardware. This gives insufficient evidence of a persistent regression or a repeatable speedup. Neither OCR graph uses FusedErfGelu. The frozen comparison includes other runtime changes since a0fb416.

The [previous default comparison](previous.jsonl) used eee19a9 with 20 timed calls per process across six alternating pairs per model. The candidate matched every output exactly. Its [family estimates](previous.csv) were +1.3% median and +2.4% p95, with an upper p95 limit of +11.5%. The point estimate is within the 5% threshold but the uncertainty is too large to claim equivalence. The two comparisons use different references and sample counts, so their estimates should not be pooled.

## Reproduce

Use the [Phase 7 archived builds](../README.md#reproduce) for a0fb416 and eee19a9 and the candidate from 8d79d34 with the geluexperiment tag. Run commands from the repository root with INPUTS pointing at the pinned models. The profiler requires Linux. Substitute an available CPU number if necessary.

```sh
go build -buildvcs=false -tags geluexperiment -o "$work/gelu" ./tools/benchworker
python3 tools/compare.py "$work/gelu" "$INPUTS" "$work/ocr.jsonl" rec det --baseline "$work/worker-a0fb416" --rounds 6 --runs 40 --seed 42 --go-only
python3 tools/phase7.py "$work/ocr.jsonl" --ocr-only

cp -r tools/ocrprofile "$work/a0fb416/tools/"
(cd "$work/a0fb416" && go build -buildvcs=false -o "$work/before" ./tools/ocrprofile)
go build -buildvcs=false -tags geluexperiment -o "$work/after" ./tools/ocrprofile
for model in rec det; do
  PYTHONPATH=tools python3 -c 'from compare import inputs; import numpy as np, sys; np.save(sys.argv[2], inputs(None,sys.argv[1],42)[0])' "$model" "$work/$model.npy"
  for version in before after; do
    taskset -c 0 "$work/$version" -runs 100 "$INPUTS/$model.onnx" "$work/$model.npy" >"$work/$model-$version.jsonl"
  done
done
python3 tools/ocr_profile.py "$work"/{rec,det}-{before,after}.jsonl
python3 tools/compare.py "$work/gelu" "$INPUTS" "$work/previous.jsonl" rec det --baseline "$work/worker-eee19a9" --rounds 6 --runs 20 --seed 42 --go-only
python3 tools/phase7.py "$work/previous.jsonl" --ocr-only
```

## Slow-call measurements

The [instrumented runs](profile.csv) record 100 calls per model and build after four warmups. Each row of the summary averages either the middle 20 calls or the five slowest, sorted by wall time. These runs are separate from the uninstrumented comparison and exclude input loading and profile serialization.

| Candidate | Middle wall time | Slowest 5 mean | Additional wall time | Additional Conv time | Conv share of increase |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Recognition](rec-after.jsonl) | 65.53 ms | 103.55 ms | 38.02 ms | 32.50 ms | 85.5% |
| [Detection](det-after.jsonl) | 66.89 ms | 92.12 ms | 25.23 ms | 22.86 ms | 90.6% |

Convolution already accounts for about four fifths of typical runtime. Its share of extra time identifies where to measure next, without identifying a particular kernel as the cause. The [frozen recognizer](rec-before.jsonl) and [frozen detector](det-before.jsonl) also spent most of the additional time inside convolution.

For the candidate, process CPU time increased by 33.80 ms and 24.97 ms respectively. The CPU clock brackets the wall timer and includes all runtime threads, so tiny negative wall-minus-CPU values are possible. Neither candidate recorded a completed GC cycle in its five slowest calls. The timers cannot distinguish changes in CPU frequency, memory stalls or contention within a convolution. Next break Conv timings down by input shape, group count and selected implementation.

See the [5×5 depthwise study](DEPTH5.md) for per-layer profiles and paired AVX2 results.
