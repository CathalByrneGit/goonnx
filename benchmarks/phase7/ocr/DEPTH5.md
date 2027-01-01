# Five-by-five depthwise convolution

The [layer trace](layers.csv) records a separate instrumented study of the OCR recognizer and detector. Each graph ran four warmups and 100 measured calls on a single CPU. Middle times average the middle 20 calls by whole-model latency. Tail times average the five slowest. Node indices refer to the optimized graph, starting at zero. Timings include any bias or activation fused into Conv. The path column identifies the convolution family. Individual channels can still take the fallback.

On the original runtime the biggest single increase was a 5×5 depthwise layer in both models. Recognition node 13 (240 × 12 × 80) increased from 2.37 to 8.29 ms. Detection node 27 (384 × 10 × 10) increased from 1.71 to 8.71 ms. Pointwise convolutions collectively contributed more additional time than depthwise convolutions in both networks. These measurements help prioritize layers for investigation.

## Implementation

The AVX2 kernel computes eight adjacent positions per tile. It keeps the original column-major tap order with separate FP32 multiply and add. It loads the weights for one column at a time and stores the output after all 25 products. The final tile overlaps the preceding one for widths not divisible by eight.

Eligibility requires unit dilation, horizontal stride one, vertical stride one or two, nonnegative padding of at most two on each edge, at least eight output columns, and at most 65,536 padded elements per channel. Each worker reuses the existing padded scratch space across channels. A channel with a zero or nonfinite weight uses the general path to preserve skipped products and border behavior. Other architectures and pure Go keep the previous implementation.

## Reproduction

Use the fixture preparation from the [OCR profile](README.md#reproduce) to create ocr-rec.npy and ocr-det.npy in the directory containing rec.onnx and det.onnx. The profile wrapper and benchmarks are test-only. Copy ocr_shapes_test.go into an archive of afc43e2 for the before trace. To measure the old kernel, also copy depth5_test.go excluding TestDepthFiveEligibility, which references the new dispatch helper.

```sh
go test -c -tags geluexperiment -o /tmp/shapes
GOONNX_OCR_SHAPES="$INPUTS" taskset -c 0 /tmp/shapes -test.cpu 1 -test.run TestOCRShapes -test.v
go test -cpu 1 -run '^$' -bench BenchmarkDepthwiseFive -benchtime 150ms -count 4
go build -buildvcs=false -tags geluexperiment -o "$work/depth5" ./tools/benchworker
python3 tools/compare.py "$work/depth5" "$INPUTS" "$work/depth5.jsonl" rec det --baseline "$work/gelu" --rounds 6 --runs 40 --seed 42 --go-only
python3 tools/phase7.py "$work/depth5.jsonl" --ocr-only
```

## Whole-model results

The [six alternating pairs per model](depth5.jsonl) used 40 warm calls per process on one logical CPU. Both workers enabled the same GELU experiment. The prior worker was the unchanged 8d79d34 executable used for the balanced screen. Neither OCR graph contains a fused GELU. This comparison is separate from the Phase 7 gate against a0fb416.

| Model | Median change | p95 change |
| --- | ---: | ---: |
| Recognition | −15.9% | −19.8% |
| Detection | −18.1% | −11.5% |
| OCR family | −17.0% | −15.7% |

The [one-sided upper 95% limits](depth5.csv) were −12.8% for median latency and −7.3% for p95. All 12 paired outputs matched the prior Go worker exactly. Both models also passed [three extra inputs each](depth5_accuracy.csv) against ONNX Runtime, with identical maximum errors before and after. The test host is shared and this study only covers one worker on one day.

## Isolated measurements

[Four alternating rounds](tiles.csv) per version gave the following median times per convolution on one logical CPU.

| Input C × H × W | Before (ms) | After (ms) |
| --- | ---: | ---: |
| 240 × 12 × 80 | 2.018 | 0.610 |
| 480 × 6 × 80 | 1.619 | 1.178 |
| 192 × 20 × 20 | 1.964 | 0.263 |
| 384 × 10 × 10 | 1.807 | 0.209 |

In the instrumented traces, the eight recognition and seven detection depthwise layers with 5×5 kernels and horizontal stride one took less time in aggregate. For recognition the middle average fell from 16.57 to 9.52 ms and the tail average from 28.56 to 25.05 ms. For detection the corresponding changes were 13.61 to 3.19 ms and 26.64 to 8.70 ms.

Whole-model averages for the slowest five calls rose in these separate traces, from 141 to 177 ms for recognition and 146 to 170 ms for detection. The traces were unpaired and included profiling overhead. The paired p95 results above provide a better estimate of normal execution, while the extreme tail remains uncertain.
