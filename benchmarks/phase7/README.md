# Phase 7 progress

See the [SmolLM2 chat replay](smolchat/README.md) for supplemental INT4, decode latency and KV-cache checks.

See the [balanced GELU and MaxPool results](pool3/README.md) for the latest single-host studies.

See the [40-call default screen and post-merge MiniLM replay](default5/README.md) for updated measurements.

The [mixed-precision MiniLM check](../compact/README.md) measured a 26.1% reduction in incremental peak memory against 496c37e, clearing the 25% threshold on that fixture. The performance requirements remain open. The following comparison tests whether the default build is a plausible candidate for dedicated-host validation.

## Single-host comparison

The initial competitive baseline a0fb416 and eee19a9 were built with Go 1.26.1. Both used AVX2 and FMA on one logical CPU of a shared AMD EPYC 9V74 cloud host. This measures cumulative changes since the competitive baseline, including Phase 6 improvements. No experimental build tags were enabled.

All 36 paired output comparisons passed against the earlier Go build. Each model used seed 42, six alternating fresh process pairs and 12 timed calls per process. Model hashes match the frozen manifest. Silero starts from zero state on every call. This run covers one synthetic input per model.

| Family | Warm median change | Upper 95% limit | p95 change | Upper 95% limit |
| --- | ---: | ---: | ---: | ---: |
| Vision | −29.2% | −26.5% | −30.0% | −26.3% |
| OCR | −10.8% | −7.8% | −6.2% | +3.1% |
| Embeddings | −6.2% | +0.9% | +1.4% | +22.4% |
| Speech | −84.6% | −82.5% | −79.5% | −75.8% |

Negative values mean lower latency. The [summary](families.csv) uses current / baseline ratios. Within each [process pair](paired.jsonl), compute the median and 95th percentile of each worker's timed calls separately. Take the geometric mean of paired ratios for each model, then the geometric mean across models within the family. For the one-sided upper limits, resample entire process pairs within each execution order separately for each model (10,000 bootstrap draws, seed 42). These limits only describe variability observed within this run. They cannot capture different hosts or days. Twelve calls per worker give a particularly weak estimate of p95.

Vision and speech clear the 15% median target in this screen. The embeddings p95 upper limit exceeds the allowed 5% regression. Both performance requirements still need repeated testing on dedicated x86 and physical ARM64, with one and four workers over two days. The roadmap also calls for broader speech and embedding coverage.

## Reproduce

From the repository root with the six pinned models in the directory named by INPUTS, use a fresh results directory and the same Go toolchain for both workers.

```sh
work=$(mktemp -d)
for rev in a0fb416 eee19a9; do
  mkdir "$work/$rev"
  git archive "$rev" | tar -x -C "$work/$rev"
  (cd "$work/$rev" && go build -buildvcs=false -o "$work/worker-$rev" ./tools/benchworker)
done
python3 tools/compare.py "$work/worker-eee19a9" "$INPUTS" "$work/paired.jsonl" mobile resnet rec det minilm silero --baseline "$work/worker-a0fb416" --rounds 6 --runs 12 --seed 42 --go-only
python3 tools/phase7.py "$work/paired.jsonl"
python3 tools/compare.py "$work/worker-eee19a9" "$INPUTS" "$work/minilm.jsonl" minilm --baseline "$work/worker-a0fb416" --rounds 8 --runs 80 --seed 42 --go-only
python3 tools/phase7.py "$work/minilm.jsonl" --minilm-only
```

## MiniLM follow-up

The [eight additional pairs](minilm.jsonl) used 80 warm calls per worker per pair, or 640 calls per build. All eight output comparisons passed. The [separate estimate](minilm.csv) shows a 0.9% median increase and an 8.4% p95 increase. The one-sided upper limits were +6.1% and +25.2% respectively. The p95 estimate exceeds the allowed +5%. The magnitude varied substantially across rounds, so a persistent regression on dedicated hardware remains unconfirmed. Keep the two studies separate because their sample counts differ.

MatMul, Erf and Softmax accounted for median shares of 46.8%, 26.8% and 8.9% of current profiled operator time. These measurements came from a separate profiling call in each worker. They identify candidates for investigation but cannot attribute the slowest calls. Next measure slow-call profiles and compare the exported MiniLM GELU sequence with an equivalent fused implementation, preserving the original numerical checks.

The [GELU follow-up](gelu/README.md) tested an opt-in fusion on the same seed and one additional input. The original seed showed a 21.2% p95 reduction against a0fb416. These candidate results remain separate from the default-build measurements above.
