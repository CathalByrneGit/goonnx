# MiniLM GELU experiment

The MiniLM export spells GELU as Div, Erf, Add, Mul and Mul. The opt-in `geluexperiment` build recognizes this exact sequence after constant folding. It requires the scalar FP32 constants √2, 1 and 0.5. Intermediate graph outputs, extra consumers, different operand order and non-scalar constants prevent fusion. The existing ONNX Gelu operator is unchanged.

## Arithmetic

The fused loop retains the FP32 division and intermediate rounding points of the export. An initial version using the standard library for every Erf call increased median latency by 7.8% and p95 by 12.9% in the paired comparison. The second version uses a degree-six Taylor polynomial evaluated in FP64 at the nearest multiple of 1/64 for magnitudes below four. A 257 × 7 table of FP64 coefficients takes 14,392 bytes. It is generated once at startup from the error function and its derivative.

The guard calls the Go library if subtracting and adding 1e-12 to the estimate produces different FP32 values. For context, the Taylor remainder alone is bounded by 136 × (1/128)^7 / 7! given a bound of 136 on the absolute seventh derivative. The latter follows from the Gaussian Fourier integral for the derivative of erf by taking absolute values. This bound concerns truncation only. Library and evaluation rounding are checked separately. Magnitudes of four or more, infinities and NaNs go directly to the standard library.

## Reproduce

Use the frozen models and toolchain described in the [family comparison](../README.md). The reference worker for the immediate comparison is eee19a9, which has the same default runtime as e563b9c. The longer-term comparison uses a0fb416.

```sh
GOONNX_ERF_SWEEP=1 go test -tags geluexperiment -run 'TestGeluErf|TestExpandedGelu' -count=1
go test -tags geluexperiment -cpu 1 -run '^$' -bench ExpandedGelu -count 5 -benchtime 200ms
go build -tags geluexperiment -buildvcs=false -o "$work/gelu" ./tools/benchworker
python3 tools/compare.py "$work/gelu" "$INPUTS" "$work/current.jsonl" minilm --baseline "$work/worker-eee19a9" --rounds 8 --runs 80 --seed 42 --go-only
python3 tools/compare.py "$work/gelu" "$INPUTS" "$work/frozen.jsonl" minilm --baseline "$work/worker-a0fb416" --rounds 6 --runs 60 --seed 47 --go-only
python3 tools/compare.py "$work/gelu" "$INPUTS" "$work/replay.jsonl" minilm --baseline "$work/worker-a0fb416" --rounds 8 --runs 80 --seed 42 --go-only
python3 tools/phase7.py "$work/replay.jsonl" --minilm-only
python3 tools/phase7.py "$work/current.jsonl" --minilm-only
python3 tools/phase7.py "$work/frozen.jsonl" --minilm-only
```

## Operator checks

The [isolated GELU benchmark](kernel.txt) used a 1 × 64 × 1536 input on one worker. Median time across five runs dropped from 2.48 ms to 1.30 ms. Allocations dropped from 35 to 9 per call. This is a microbenchmark. The [additional model comparisons](accuracy.csv) on seeds 43, 44 and 45 passed against ONNX Runtime. Maximum absolute error was identical to the previous runtime in each case.

## Results on shared Linux amd64

Single-worker AMD EPYC 9V74, Go 1.26.1. Alternating process pairs, one 64-token MiniLM input per study. Each percentage is the geometric mean of within-pair current / baseline ratios minus one. Upper limits use the [Phase 7 resampling procedure](../README.md).

| Experiment | Seed | Pairs × calls per worker | Median change | p95 change | p95 upper 95% limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Library-only fusion vs prior runtime](library.jsonl) | 42 | 8 × 80 | +7.8% | +12.9% | +21.0% |
| [Guarded fusion vs prior runtime](current.jsonl) | 42 | 8 × 80 | −11.4% | −8.0% | +3.3% |
| [Guarded fusion vs competitive baseline](frozen.jsonl) | 47 | 6 × 60 | −14.0% | −14.7% | −5.2% |
| [Guarded fusion vs competitive baseline, regression replay](replay.jsonl) | 42 | 8 × 80 | −16.9% | −21.2% | −14.5% |

The library-only run was a discarded prototype. All three guarded studies had zero maximum absolute difference from their respective Go baselines in every pair. The exhaustive test compared all 369,098,752 signed FP32 inputs with magnitudes from 2⁻²⁰ inclusive to 4 exclusive against FP32-rounded math.Erf on this host. There were no bit differences. Below that range the guard interval spans multiple FP32 values and forces the library fallback. This evidence is specific to the tested platform.

The p95 limits for this candidate cleared the +5% threshold in all three screens. Keep the experiment opt-in. The last row repeats the earlier regression study's seed, run length and baseline. The first three measurements used prototype workers before the build flag was added. The replay used the final tagged worker. These runs cannot establish the Phase 7 cross-hardware target. Test additional sequence lengths, dedicated machines and concurrent workers before enabling the fusion by default.
