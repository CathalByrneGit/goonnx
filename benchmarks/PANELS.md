# Partial convolution panels

The tuner can now evaluate direct packing for 3×3 convolutions with horizontal stride one and output widths of at least 16 that are not multiples of 16. The last 16-wide store overlaps its predecessor. Bias and activation run once after the row is complete. A worker owns the entire row. Existing default selection remains unchanged.

## Isolated measurements

Run `go test -run '^$' -bench PartialPanels -cpu 1 -benchtime 100ms -count 3`. These [three short samples](panels-bench.txt) use 32 input and output channels, a 3×3 filter, height 28 and one worker. Values are median microseconds per convolution.

| Width | im2col | Panels |
| --- | ---: | ---: |
| 28 | 892 | 501 |
| 56 | 1525 | 934 |
| 80 (aligned control) | 2094 | 1014 |
| 81 | 2649 | 1585 |

For width 56 the direct path requests 288 × 16 × 4 = 18,432 bytes of panel scratch. The serial im2col matrix alone requests 288 × 28 × 56 × 4 = 1,806,336 bytes. These are logical buffer sizes before pool rounding. Peak resident memory depends on other allocations.

## Whole-model screening

The [prototype timings](panels-screen.jsonl) compare 85bdf86 (b9) with an experimental worker (f9) forcing the wider eligibility wherever possible, including filters outside the final tuning scope. Two rounds alternated worker order on CPU 0 with seed 42, four warm measurements each and 100 for Silero. Each array contains nanoseconds. The prototype was slower by 9% and 15% for ResNet and 9% and 26% for OCR detection. The shared host was noisy even for unaffected models. These results rule out recommending a blanket change on current evidence. They do not measure a tuned plan.

The [reference checks](panels-reference.txt) cover the forced prototype on all six models with seeds 42–44 using tools/compare.py inputs and tolerances against ONNX Runtime. Columns give model, seed, status and maximum absolute error. All 18 passed. The committed implementation adds tuning and fused-output tests. Validate saved plans on held-out inputs and dedicated hardware before considering default changes.
