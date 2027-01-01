# Default build after the 5×5 depthwise change

This [paired run](paired.jsonl) compares 5183432 with a0fb416 on one logical CPU of a shared AMD EPYC 9V74 using Go 1.26.1 and AVX2+FMA. Both binaries use default build tags. This measures cumulative runtime changes. The [isolated OCR study](../ocr/DEPTH5.md) compares the kernel change with a more recent candidate.

Each of six pinned networks used one synthetic input, six alternating process pairs and 40 measured warm calls per process. The [family report](families.csv) and [model breakdown](models.csv) follow the [paired bootstrap method](../README.md). Each upper limit is one-sided at 95%. Negative changes indicate lower latency.

## Reproduction

Use a fresh work directory and set INPUTS to the directory containing the six [pinned models](../../models.sha256). Run from the repository root on Linux amd64.

```sh
work=$(mktemp -d)
for rev in a0fb416 5183432; do
  mkdir "$work/$rev"
  git archive "$rev" | tar -x -C "$work/$rev"
  (cd "$work/$rev" && go build -buildvcs=false -o "$work/worker-$rev" ./tools/benchworker)
done
python3 tools/compare.py "$work/worker-5183432" "$INPUTS" "$work/paired.jsonl" mobile resnet rec det minilm silero --baseline "$work/worker-a0fb416" --rounds 6 --runs 40 --seed 42 --go-only
python3 tools/phase7.py "$work/paired.jsonl"
python3 tools/phase7.py "$work/paired.jsonl" --by-model
CPU=0 sh benchmarks/phase7/default5/study.sh
```

## Results against the frozen baseline

All 36 output checks passed against the Go baseline. Maximum absolute difference across the suite was 3.88e−7 or less.

| Family | Median change | Upper limit | p95 change | Upper limit |
| --- | ---: | ---: | ---: | ---: |
| Vision | −29.4% | −26.5% | −30.1% | −26.0% |
| OCR | −16.1% | −12.7% | −16.5% | −10.9% |
| Embeddings | +13.0% | +17.1% | +17.5% | +24.8% |
| Speech | −88.5% | −86.6% | −82.1% | −74.1% |

Vision and speech cleared the 15% median reduction threshold even at the upper limits. OCR cleared it on the point estimate. MiniLM exceeded the allowed 5% p95 regression. Dedicated x86 and physical ARM64 runs with one and four workers over two days remain outstanding.

MobileNet median fell 52.5%, while ResNet median rose 5.0%. ResNet p95 rose 2.7% with an upper limit of +8.5%. Repeat ResNet separately before assuming this change persists. The median profiled Conv time across the six ResNet processes was 98.56 ms on the baseline and 100.60 ms on the candidate. A single instrumented call per process cannot establish causality.

## Direct pointwise experiment

The [study script](study.sh) copies the 4×16 AVX2 store kernel into a temporary archive and changes the activation step from 64 bytes to the output row stride. This works for contiguous 1×1 convolution with unit stride and no padding. The [benchmark](direct_test.go.txt) checks equal outputs against the packing path on full tiles with deterministic finite inputs. It excludes bias, activation and parallel execution.

The [six alternating pairs](pointwise.csv) per shape use one CPU and 200 ms benchmark targets. M is output channels, N is spatial positions and K is input channels. Changes compare median ns/op for direct reads against packing.

| M × N × K | Direct time change | Faster pairs |
| --- | ---: | ---: |
| 32 × 25600 × 16 | +3.9% | 3/6 |
| 48 × 6400 × 48 | −14.8% | 5/6 |
| 96 × 1600 × 96 | −2.6% | 3/6 |
| 240 × 960 × 240 | +3.7% | 4/6 |
| 480 × 480 × 480 | +16.0% | 0/6 |

Keep packing by default. Direct reads lost every pair on the largest channel count. The 48-channel detector layer warrants a repeat with fused output processing before considering a specialized path.

## MiniLM follow-up after the browser merge

The [six-pair replay](replay.jsonl) compares af09fca built with geluexperiment to the same revision with default tags. It includes the browser, WebAssembly SIMD and NPY reader changes merged into the performance branch. Each process timed 80 calls at length 64. The fused worker reduced median latency by 20.5% and p95 by 25.1%, with upper limits of −17.5% and −20.8% respectively. All six output comparisons had zero maximum absolute difference. This comparison uses a different baseline from the family screen. Keep fusion opt-in pending repeated cross-platform checks.

```sh
mkdir "$work/af09fca"
git archive af09fca | tar -x -C "$work/af09fca"
(cd "$work/af09fca" && go build -buildvcs=false -o "$work/default" ./tools/benchworker && go build -buildvcs=false -tags geluexperiment -o "$work/fused" ./tools/benchworker)
python3 tools/compare.py "$work/fused" "$INPUTS" "$work/replay.jsonl" minilm --baseline "$work/default" --rounds 6 --runs 80 --seed 42 --go-only
python3 tools/phase7.py "$work/replay.jsonl" --minilm-only
```
