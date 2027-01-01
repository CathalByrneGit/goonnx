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

The split2, split4 and interleave build tags are mutually exclusive. All are opt-in. The current split2 implementation and the interleave experiment are described below.

## Initial timing and decision (8ce4698)

Single-worker packed projections on a shared AMD EPYC 9V74, Go 1.26.1. The output width was 576. Each cell gives median microseconds across three 150 ms runs, rotating the order of the three binaries between rounds.

| Rows | Inner dimension | Default | Two parts | Four parts |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 576 | 34.2 | 35.3 | 30.9 |
| 1 | 1536 | 91.9 | 92.4 | 122.0 |
| 64 | 576 | 584.7 | 692.7 | 699.8 |
| 64 | 1536 | 1805.1 | 2201.3 | 2146.2 |

Both prototypes slowed the measured 64-row projections by 18–22%. Full decoder timings in the CSV are exploratory medians over seven calls excluding prefill. They vary by prompt and run order. Keep the existing default. The next experiment should use multiple independent accumulators inside the SIMD loop to avoid the extra calls and temporary partial sums, then repeat the numerical checks on fresh inputs.

## AVX2 register accumulation

Two experiments target the overhead of temporary partial sums. Both apply only to even inner dimensions of at least 256 and preserve the same order across single-row and four-row paths.

- **interleave** keeps independent even- and odd-index FMA chains in YMM registers. The four-row kernel takes two passes over the packed weight panel, each computing two rows. This fits eight partial vectors plus operands in the 16 available registers.
- **split2** keeps the original contiguous halves. The single-row kernel reads two streams and reduces in registers. For four rows the existing store kernel writes the first half into the output. The accumulating kernel computes the second half independently and adds the first at the end. This avoids separate scratch buffers. The full-prefix output arrays were byte-identical to the previous split2 build for all four prompts.

### Accuracy

[Decoder results](avx.csv) reuse the matching default and split4 runs from the initial study. The same four prompts and 1,572,864 logits per build allow a direct numerical comparison. These prompts are now known to the experiment. The decoder timing columns span different runs on shared hardware.

| Build | FP64 violations | ORT violations | Wrong tokens | Maximum cached vs full difference |
| --- | ---: | ---: | ---: | ---: |
| Default | 112 | 346 | 0 | 0 |
| Optimized split2 | 11 | 28 | 0 | 0 |
| Interleave | 14 | 121 | 0 | 0 |
| Split4 | 19 | 12 | 0 | 0 |

All builds still exceed the strict gate on short prompts. The even/odd ordering improved FP64 accuracy over the default, but it gave more cross-runtime violations than the contiguous halves.

### Performance

[Raw measurements](avx_timing.csv) include four 100 ms samples per build per shape on one worker (Go 1.26.1, AMD EPYC 9V74). The order rotated by one build each round starting with default, interleave, optimized split2 and the original split2 from 8ce4698. Run the following for each build, omitting the tag for default.

```sh
go test -tags interleave -cpu 1 -run '^$' -bench '^Benchmark(Accumulation|PanelGEMM)$' -benchtime 100ms
```

Median time in microseconds for packed weights with 576 output columns.

| Rows | Inner dimension | Default | Original split2 | Optimized split2 | Interleave |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 576 | 42.3 | 39.3 | 30.6 | 29.4 |
| 1 | 1536 | 94.5 | 106.5 | 77.2 | 67.4 |
| 64 | 576 | 596.3 | 682.3 | 673.0 | 634.3 |
| 64 | 1536 | 1769.6 | 1884.2 | 2236.1 | 2434.4 |

Both new builds improved the observed single-row medians and slowed both prefill shapes relative to default. Across the 12 additional panel shapes, the results were mixed. Even the Silero shape with inner dimension 128, which bypasses both experimental paths, varied by 37% between default and split2. The noise precludes a reliable end-to-end speed claim.

Keep the default. Prioritize a dedicated-host replay of split2 because it preserved the prior accuracy with the lowest FP64 violation count. Switching the summation order solely for single-row calls would jeopardize exact agreement with full-prefix execution.

Both variants passed [all 12 additional numerical checks](avx_accuracy.csv) against ORT on MobileNetV2, ResNet, OCR recognition and detection, MiniLM and Silero. Each model used one synthetic input (seed 45) per build. These checks cover correctness only.

## Paired prefill measurements

The latest split2 four-row kernel traverses both halves in one assembly call. It shares one input offset across the four rows and unrolls two inner steps at a time. A single extra step handles odd half lengths. The first partial sum still goes to the output buffer. This preserves the FP32 addition order of the two-call version in d3bdd5c. The default and single-row kernels are unchanged.

The four full-prefix SmolLM2 output files matched d3bdd5c split2 byte for byte (1,572,864 logits). Cached outputs matched full prefixes exactly. The strict comparison with ORT still has 28 violations. A separate unit test compares every output bit and untouched padding for ten inner dimensions, including 258 and 1534.

[Paired measurements](prefill.csv) use the same process, buffers and traversal for all three kernels. Each shape ran in 24 rounds per run, cycling through all six execution orders. Each of three logical CPUs ran the study twice, sequentially, giving 144 paired samples per shape. Each sample averages repeated projections. The table gives the median of within-round time ratios minus one. Negative values indicate a lower time for the unrolled kernel.

| Rows × outputs × inner width | vs default | vs previous split2 | Faster than default |
| --- | ---: | ---: | ---: |
| 64 × 576 × 576 | −3.2% | −1.5% | 88/144 |
| 64 × 576 × 1536 | +2.9% | +1.8% | 65/144 |
| 64 × 384 × 384 | −3.1% | −2.5% | 87/144 |
| 64 × 384 × 1536 | −1.3% | −2.3% | 76/144 |
| 24 × 576 × 864 | −2.2% | −2.1% | 77/144 |

This measures packed tile execution only. The earlier separate-process measurements included the dense dispatch path and were sensitive to host variability. The two studies cannot establish an end-to-end speedup. Keep split2 opt-in pending dedicated-host validation.

Reproduce on Linux amd64 with AVX2 and FMA. Substitute CPUs allowed by the local scheduler.

```sh
go test -tags split2 -c -o /tmp/prefill
for cpu in 0 1 2 0 1 2; do
  GOONNX_PREFILL=1 taskset -c "$cpu" /tmp/prefill -test.cpu 1 -test.run TestPrefillStudy -test.v
done
```

[Six network checks](prefill_accuracy.csv) with seed 46 passed against ONNX Runtime. The previous and unrolled split2 kernels produced the same maximum absolute error on each network. These checks cover one input per network and do not establish end-to-end latency.
