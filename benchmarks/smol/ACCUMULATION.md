# SmolLM2 accumulation order experiment

The default amd64 kernel accumulates a dot product in one FP32 FMA chain. Two opt-in research builds split the inner dimension into two or four contiguous equal parts. Each part uses the existing AVX2 FMA kernel. The four-part reduction computes (a + b) + (c + d). The same ordering applies to one-row and four-row overwrite kernels for inner dimensions of at least 256 divisible by the part count. The accumulating kernel and generic fallback are unchanged.

## Independent numerical comparison

[Per-prompt results](accum.csv) cover the original 4- and 64-token prompts and two additional deterministic token sequences (NumPy seed 202606), each followed by eight ORT greedy choices. All builds replay identical prefixes. The independent FP64 decoder uses the exported constant precision. Each build evaluates 1,572,864 logits, with a threshold of 1e-5 + 1e-4 × |reference|.

| Parts | Mean absolute error vs FP64 | Violations vs FP64 | Violations vs ORT |
| ---: | ---: | ---: | ---: |
| 1 | 1.024e-5 | 112 | 346 |
| 2 | 7.620e-6 | 11 | 28 |
| 4 | 6.285e-6 | 19 | 12 |

All 32 token choices matched both references in each build. Cached and full-prefix Go logits agreed exactly. All violations were on the two short prompts. Against FP64 the held-out short prompt contributed 107, 6 and 18 violations respectively. The four-part build improved aggregate mean error by 39% but the two-part build had fewer FP64 violations. Neither cleared the strict gate. The small synthetic sample limits generalization.

## Reproduction

Use an amd64 host with AVX2 and FMA. Start from the [SmolLM2 fixtures](README.md#reproduce) and a fresh output directory. The script creates temporary models beside the originals using hard links. It retains raw decoder measurements and Go outputs in the report directory.

```sh
OPENBLAS_NUM_THREADS=1 python3 tools/smol_accum.py /tmp/smol.safe /tmp/smol /tmp/accum-report
go test -cpu 1 -run TestAccumulationOrder -bench BenchmarkAccumulation -benchtime 150ms
go test -tags split2 -cpu 1 -run TestAccumulationOrder -bench BenchmarkAccumulation -benchtime 150ms
go test -tags split4 -cpu 1 -run TestAccumulationOrder -bench BenchmarkAccumulation -benchtime 150ms
```

The two build tags are mutually exclusive. Neither is enabled by default.

## Timing and decision

Single-worker packed projections on a shared AMD EPYC 9V74, Go 1.26.1. The output width was 576. Each cell gives median microseconds across three 150 ms runs, rotating the order of the three binaries between rounds.

| Rows | Inner dimension | Default | Two parts | Four parts |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 576 | 34.2 | 35.3 | 30.9 |
| 1 | 1536 | 91.9 | 92.4 | 122.0 |
| 64 | 576 | 584.7 | 692.7 | 699.8 |
| 64 | 1536 | 1805.1 | 2201.3 | 2146.2 |

Both prototypes slowed the measured 64-row projections by 18–22%. Full decoder timings in the CSV are exploratory medians over seven calls excluding prefill. They vary by prompt and run order. Keep the existing default. The next experiment should use multiple independent accumulators inside the SIMD loop to avoid the extra calls and temporary partial sums, then repeat the numerical checks on fresh inputs.
