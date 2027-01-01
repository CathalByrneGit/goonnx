# Balanced GELU candidate screen

The [six-network run](paired.jsonl) compares 8d79d34 built with `geluexperiment` against the frozen a0fb416 runtime. It includes all intervening changes. Of the six model profiles, only MiniLM executed FusedErfGelu. The comparison cannot attribute changes in other models to the fusion.

## Phase 7 criteria

All 36 output checks passed against the Go baseline. On this host, vision and speech each cleared the 15% warm median reduction threshold even at the one-sided upper limits. OCR exceeded the 5% p95 regression limit. The embedding p95 estimate improved, but its upper limit also exceeded the threshold. Neither performance criterion has completed the required cross-host and multi-day validation. The 26.1% incremental peak memory reduction is a separate [compact MiniLM result](../../compact/README.md).

| Family | Median change | Upper 95% limit | p95 change | Upper 95% limit |
| --- | ---: | ---: | ---: | ---: |
| Vision | −24.1% | −18.5% | −20.5% | −12.3% |
| OCR | −1.0% | +6.5% | +7.6% | +20.8% |
| Embeddings | −14.0% | −8.4% | −7.3% | +20.8% |
| Speech | −85.6% | −83.5% | −82.1% | −77.7% |

[Family ratios](families.csv) use the [paired bootstrap method](../README.md) with one worker, seed 42, six alternating pairs and 12 timed calls per process. Negative changes mean lower latency. These short runs give weak estimates of p95. The shared x86 host exposed three logical CPUs with a two-CPU quota. It cannot supply the dedicated four-worker or ARM64 results.

The OCR recognizer had a +15.3% p95 estimate and the detector +0.4%. Recognition p95 ratios ranged from 0.76 to 1.84 across the six pairs. The next diagnostic should use longer paired runs on those two models, profile slow invocations separately and compare against both the frozen worker and the previous default worker.

## MiniLM length checks

| Tokens | Median change | p95 change | p95 upper 95% limit |
| ---: | ---: | ---: | ---: |
| [16](length16.jsonl) | −20.4% | −24.4% | −5.8% |
| [64](paired.jsonl) | −14.0% | −7.3% | +20.8% |
| [128](length128.jsonl) | −18.2% | −13.6% | −5.3% |
| [256](length256.jsonl) | −10.2% | −7.7% | −1.6% |

All 24 MiniLM comparisons against a0fb416 had zero maximum absolute difference. In [independent seed-48 checks](accuracy.csv) all four lengths passed against ONNX Runtime. The maximum absolute error was identical to the previous default for each length and at most 4.18e-6.

The 64-token row comes from the family screen. The other lengths use separate runs. Each uses 12 calls per worker per round. Keep these separate from the [80-call study](../gelu/README.md) where MiniLM p95 improved by 21.2% on the same input. A favorable point estimate in both studies does not remove the uncertainty of the shorter run.

## Reproduction

Use the [Phase 7 build commands](../README.md#reproduce) to create the two reference workers. Run from the repository root with INPUTS pointing to the model directory and a fresh work directory containing those binaries.

```sh
go build -buildvcs=false -tags geluexperiment -o "$work/gelu" ./tools/benchworker
python3 tools/compare.py "$work/gelu" "$INPUTS" "$work/balanced.jsonl" mobile resnet rec det minilm silero --baseline "$work/worker-a0fb416" --rounds 6 --runs 12 --seed 42 --go-only
python3 tools/phase7.py "$work/balanced.jsonl"
for n in 16 128 256; do
  python3 tools/compare.py "$work/gelu" "$INPUTS" "$work/length$n.jsonl" minilm --minilm-length "$n" --baseline "$work/worker-a0fb416" --rounds 6 --runs 12 --seed 42 --go-only
  python3 tools/phase7.py "$work/length$n.jsonl" --minilm-only
done
for n in 16 64 128 256; do
  python3 tools/compare.py "$work/gelu" "$INPUTS" "$work/check$n.jsonl" minilm --minilm-length "$n" --baseline "$work/worker-eee19a9" --rounds 1 --runs 1 --seed 48
done
```

The standard family report only accepts MiniLM at length 64. Use a separate log per length for the isolated reports. Old logs without an explicit length used 64 tokens.
