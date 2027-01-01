# Balanced GELU screen and ResNet pooling

The two studies below use separate binaries and baselines. Both ran on one logical CPU of a shared AMD EPYC 9V74 with Go 1.26.1, seed 42, six alternating fresh process pairs and 40 measured warm calls per process. Changes use the [paired bootstrap method](../README.md) with one-sided 95% upper limits. Negative latency changes are faster.

## Reproduction

Run from the repository root on Linux amd64 with INPUTS pointing to the [pinned models](../../models.sha256). The default runtime at af09fca has the same Go inference code as 7ef6bf5. The latter only added benchmark reports and Python tooling.

```sh
work=$(mktemp -d)
for rev in a0fb416 af09fca 7ef6bf5; do
  mkdir "$work/$rev"
  git archive "$rev" | tar -x -C "$work/$rev"
  (cd "$work/$rev" && go build -buildvcs=false -o "$work/$rev.bin" ./tools/benchworker)
done
(cd "$work/7ef6bf5" && go build -buildvcs=false -tags geluexperiment -o "$work/fused" ./tools/benchworker)
python3 tools/compare.py "$work/fused" "$INPUTS" "$work/full.jsonl" resnet mobile rec det minilm silero --baseline "$work/a0fb416.bin" --rounds 6 --runs 40 --seed 42 --go-only
python3 tools/phase7.py "$work/full.jsonl"
python3 tools/phase7.py "$work/full.jsonl" --by-model

cp maxpool3_test.go "$work/7ef6bf5/"
(cd "$work/7ef6bf5" && go test -c -o "$work/before")
go test -c -o "$work/after"
for mode in before after after before before after after before before after after before; do
  taskset -c 0 "$work/$mode" -test.cpu 1 -test.run TestMaxPool3Windows -test.bench BenchmarkResNetMaxPool3 -test.benchtime 250ms
done
go build -buildvcs=false -o "$work/pool" ./tools/benchworker
python3 tools/compare.py "$work/pool" "$INPUTS" "$work/resnet.jsonl" resnet --baseline "$work/af09fca.bin" --rounds 6 --runs 40 --seed 42 --go-only
python3 tools/phase7.py "$work/resnet.jsonl" --single-model resnet
```

## Balanced candidate

The [six-network study](full.jsonl) compares 7ef6bf5 with geluexperiment against the frozen a0fb416 default. It predates the pooling change. All 36 Go comparisons passed with maximum absolute error below 3.88e−7. Only MiniLM executed FusedErfGelu. The rest of the [model-level measurements](models.csv) reflect cumulative changes since the baseline.

| [Family](families.csv) | Median change | Upper limit | p95 change | Upper limit |
| --- | ---: | ---: | ---: | ---: |
| Vision | −30.5% | −28.4% | −31.0% | −28.7% |
| OCR | −15.6% | −12.8% | −12.1% | −6.3% |
| Embeddings | −15.4% | −10.4% | −18.7% | −9.7% |
| Speech | −89.4% | −88.8% | −85.2% | −78.9% |

Vision and speech cleared the 15% median target even at the upper limits. Every family stayed below the 5% p95 regression limit. Keep the fusion opt-in pending dedicated x86 and physical ARM64 runs with one and four workers over two days.

ResNet alone moved +0.6% at the median and +0.2% at p95. The previous [default screen](../default5/README.md) measured +5.0% and +2.7%. The new estimate is close to parity, though the p95 upper limit of +6.2% still leaves room for a slowdown.

## MaxPool follow-up

For 3×3 MaxPool with unit dilation, complete windows now read three contiguous slices in row order, preserving the original negative infinity initializer and max sequence. Padded borders still use the general loop. The [isolated benchmark](kernel.csv) uses ResNet's 64 channels at 112×112, stride two and one pixel of padding. Median time fell from 9.23 to 3.15 ms (65.9% lower), with improvements in all six pairs.

The [isolated ResNet comparison](resnet.jsonl) used default tags for both workers. Only the pooling optimization changed in the runtime. All six outputs matched exactly. Median latency fell 7.5% (upper limit −3.5%). The p95 estimate fell 1.8%, with an upper limit of +8.9%. Repeat on a dedicated host before concluding that tail latency improved.

All seven [independent checks](accuracy.csv) against ONNX Runtime 1.32.0 passed on seed 49 using the existing output tolerances. Reproduce with the two workers built above.

```sh
PYTHONPATH=tools python3 benchmarks/phase7/pool3/check.py "$INPUTS" "$work/fused" "$work/pool"
```
