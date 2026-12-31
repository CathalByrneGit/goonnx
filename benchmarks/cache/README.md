# Cache traversal experiment

The [patch](blocked.patch) is an experiment against dd8381a. It changes two schedules together.

- Dynamic GEMM with at least 16 rows and 64 columns reuses a four-row block across up to four adjacent 16-column panels. The scratch target is 128 KiB with a minimum of one panel. The existing large-output heuristic takes precedence.
- Prepacked GEMM visits up to four panels per strip of 16 rows. The last strip may be shorter. The epilogue still runs once per worker's column range.

The [timing samples](paired.jsonl) contain nanoseconds for the original worker (b10) and the blocked worker (f10). Four rounds alternated process order on CPU 0 with one Go worker, synthetic seed 42, six warm measurements per process and 100 for Silero. Each table entry is the median of four process medians in milliseconds. This shared AMD EPYC host has substantial run-to-run noise.

| Model | Original | Blocked |
| --- | ---: | ---: |
| MobileNetV2 | 28.141 | 25.904 |
| ResNet-18 | 129.498 | 125.902 |
| OCR recognition | 86.648 | 89.006 |
| OCR detection | 79.046 | 88.477 |
| MiniLM | 61.685 | 58.912 |
| Silero VAD | 0.169 | 0.129 |

**Decision** — keep the current traversal. MobileNetV2 improved in every round, but detection slowed by 11.9% at the median. Silero's single-row packed projection still visits panels in the same order, making its apparent 24% gain a poor indicator of cache reuse. All 18 reference checks passed. The two schedules were tested together, so isolate them on a dedicated host before considering shape-specific dispatch.

## Reproduce

Use the [Linux setup](../../COMPETITIVE.md#reproduction-on-linux) with the six reference models. From the repository root, use a fresh temporary worktree to isolate the experimental patch.

```sh
set -e
root="$PWD"
tmp=$(mktemp -d)
git worktree add --detach "$tmp/src" dd8381a
(
  cd "$tmp/src" || exit 1
  go build -o "$tmp/base" ./tools/benchworker
  git apply --unidiff-zero "$root/benchmarks/cache/blocked.patch"
  go build -o "$tmp/blocked" ./tools/benchworker
)
python3 tools/compare.py "$tmp/blocked" bench-inputs "$tmp/paired.jsonl" rec det resnet minilm mobile --baseline "$tmp/base" --go-only --rounds 4 --runs 6
python3 tools/compare.py "$tmp/blocked" bench-inputs "$tmp/speech.jsonl" silero --baseline "$tmp/base" --go-only --rounds 4 --runs 100
for seed in 42 43 44; do
  python3 tools/compare.py "$tmp/blocked" bench-inputs "$tmp/check-$seed.jsonl" mobile resnet rec det minilm silero --seed "$seed" --rounds 1 --runs 1
done
```

The new paired mode records the workers as baseline and go, and compares outputs against the baseline. Use the separate reference runs to check against ONNX Runtime. The [reference log](reference.txt) gives model, seed, status and maximum absolute error against ONNX Runtime using the tolerances in tools/compare.py.

## Isolating dynamic and prepacked traversal

At revision 534863f, Go 1.26.1 on a shared AMD EPYC 9V74, we built two separate workers. Go overlays applied only the gemm.go or packed.go portion of the patch. Each ran the dense boundary and prepared-weight tests. The production implementation remains unchanged.

[Six pairs per shape](shapes.csv) alternated the baseline and candidate processes on CPU 0 with one worker. Ratios below are medians of individual blocked time divided by baseline time. Values below one favor blocking.

| Path and shape (M×N×K) | Ratio | Blocked wins |
| --- | ---: | ---: |
| Dynamic OCR recognition 240×960×240 | 0.797 | 4/6 |
| Dynamic OCR detection 4×25600×24 (unchanged schedule) | 1.504 | 1/6 |
| Prepacked OCR recognition 40×240×120 | 0.765 | 6/6 |
| Prepacked MiniLM 64×384×384 | 1.216 | 1/6 |

The unchanged detection schedule varied enough to warrant a second test. The [same-process OCR check](ocr.csv) ran each schedule 150 times per sample, alternating order across 24 pairs. Both schedules passed a scalar reference check before timing. The 40-row result reversed. With rows 32, 40 and 48 respectively the median ratios were 1.034, 1.018 and 0.939, with 10, 11 and 15 wins out of 24. The 40-row median was 0.930 when baseline ran first and 1.023 when blocked ran first.

The [dynamic](dynamic.jsonl) and [prepacked](prepacked.jsonl) whole-model checks covered all six networks between them. Each used seed 42, two rounds and four calls per worker. All 14 comparisons had zero maximum absolute difference against the baseline Go worker. These are regression checks. They use the previous implementation as the reference and have too few samples for speed claims. Prepacked OCR recognition slowed in both rounds.

**Decision** — no new shape rule. Test on a dedicated host before investing in more traversal complexity. The measurements do not establish that the 48-row case will generalize.

### Repeat the isolated experiment

Run from the repository root. Choose an allowed CPU in place of 0 as needed.

```sh
d=$(mktemp -d)/isolated
taskset -c 0 bash benchmarks/cache/isolate.sh "$d"
python3 benchmarks/cache/summarize.py "$d" > "$d/shapes.csv"
GOMAXPROCS=1 taskset -c 0 go test -tags cacheexperiment -count=1 -run '^TestPackedPairs$' -v
python3 tools/compare.py "$d/dynamic.worker" bench-inputs "$d/dynamic.jsonl" mobile resnet rec det --baseline "$d/base.worker" --go-only --rounds 2 --runs 4
python3 tools/compare.py "$d/prepacked.worker" bench-inputs "$d/prepacked.jsonl" minilm rec silero --baseline "$d/base.worker" --go-only --rounds 2 --runs 4
```
