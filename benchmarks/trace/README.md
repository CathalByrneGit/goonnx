# Where TinyStories logits diverge

The [complete decoder test](../DECODER.md) still fails the original cross-runtime FP32 gate. No production kernel or tolerance changed. On the four sampled prefixes, differences accumulated along the graph. No single operator reproduced an out-of-tolerance result when both runtimes received identical inputs.

## Results

The first nonzero difference in all four traces was the first LayerNormalization (x3), with maximum absolute error between 2.38e-7 and 7.16e-7. The first threshold crossings were also at normalization outputs. This locates where earlier differences became visible under the test tolerance. It does not establish a normalization bug.

| Prefix | First traced threshold crossing | Untraced logits outside tolerance | Max Go vs FP64 | Max ORT vs FP64 |
| ---: | --- | ---: | ---: | ---: |
| [4](4.csv) | x99, final normalization | 14 | 4.43e-5 | 2.70e-5 |
| [35](35.csv) | x80, block 7 | 101 | 3.19e-5 | 7.93e-5 |
| [225](225.csv) | x56, block 5 | 40 | 3.49e-5 | 4.49e-5 |
| [256](256.csv) | x56, block 5 | 8 | 4.49e-5 | 2.70e-5 |

Each prefix has 50,257 logits. FP64 uses NumPy to evaluate the same exported weights and operations in higher precision. Neither runtime had the smaller maximum discrepancy at every length. This check does not validate the export against the original training framework.

## Method

1. Measure the original graph and a copy exposing every operator output. Instrumentation can change fusion decisions. Go logits were unchanged. ONNX Runtime logits shifted by at most 4.77e-6. Use the Untraced row for the original comparison.
2. Feed every intermediate from the ONNX Runtime trace into both engines as a graph input. This isolates operator arithmetic from upstream drift. All 110 output tensors per prefix passed, including every live cache. Maximum isolated final projection error was 4.77e-7.
3. Compare full-graph states with the FP64 calculation. CSV errors are maximum absolute differences. Outside counts use 1e-5 absolute plus 1e-4 relative to the reference. The trace tool fails on isolated discrepancies. The separate decoder checker enforces the full-graph gate.

## Higher-precision experiment

The [experimental patch](wide.patch) widened dot products and weighted value accumulation in row attention to FP64. Across the same 64 greedy choices, [logit violations](wide.jsonl) rose from 2,558 to 2,939. Cached and uncached Go logits remained identical. Keep the existing implementation. The next useful numerical test is to compare normalization and residual accumulation schemes against FP64 on independent prompts, retaining both original and instrumented graphs as controls.

## Reproduce

Generate the fixture using the [decoder instructions](../DECODER.md). Run from the repository root with Go 1.26.1, ONNX 1.24.0 and ONNX Runtime 1.32.0.

```sh
tmp=$(mktemp -d)
go build -o "$tmp/worker" ./tools/benchworker
export GOMAXPROCS=1 OPENBLAS_NUM_THREADS=1
for n in 4 35 225 256; do
  python3 tools/trace_decoder.py "$tmp/worker" /tmp/stories-fixture "$n" > "$tmp/$n.csv"
done
git worktree add --detach "$tmp/src" 51de136
git -C "$tmp/src" apply --unidiff-zero "$PWD/benchmarks/trace/wide.patch"
(cd "$tmp/src" && go build -o "$tmp/wide" ./tools/decoder)
taskset -c 0 "$tmp/wide" /tmp/stories-fixture > "$tmp/wide.jsonl"
```

The final command exits nonzero for the documented threshold failures.
