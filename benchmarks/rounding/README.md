# TinyStories normalization and residual rounding

**Decision** — keep the current arithmetic and FP32 threshold. The [layer trace](../trace/README.md) found the first tolerance crossings at normalization outputs. Delaying the rounding of the normalized values did not resolve the accumulated drift.

## Independent prompts

The [screen](results.csv) used eight distinct fixed prompts of 9–12 tokens from the TinyStories vocabulary. Each case measured all 50,257 next-token logits, giving 402,056 comparisons per variant. All variants picked the same top token as ONNX Runtime on every prompt. These are numerical diagnostics on a small sample. They do not measure text quality.

| Variant | Outside ORT tolerance | RMS error vs FP64 | Maximum absolute error vs ORT |
| --- | ---: | ---: | ---: |
| Go baseline | 114 | 5.425e-6 | 5.245e-5 |
| Later normalization rounding | 209 | 5.803e-6 | 5.817e-5 |
| Residual before bias | 145 | 5.024e-6 | 4.578e-5 |
| Both | 129 | 4.740e-6 | 4.721e-5 |
| ORT default | 0 | 5.761e-6 | 0 |
| ORT graph optimizations disabled | 0 | 5.738e-6 | 4.768e-6 |

The [normalization patch](norm.patch) keeps the existing FP64 mean and variance calculation and delays conversion to FP32 until after scale and bias. This also bypasses vector normalization. The residual experiment changes the graph at 16 sites from (projection + bias) + skip to (projection + skip) + bias. It can affect fusion. NumPy FP64 evaluations of the two graph orders agreed within 1e-10 absolute and relative tolerances. The comparison target for Go remains the original FP32 ORT graph with absolute tolerance 1e-5 plus 1e-4 times the magnitude of the reference. RMS here is the square root of the mean of the eight squared per-prompt RMS values.

The combined variant reduced the pooled RMS by 12.6% but improved the number outside tolerance on only five of eight prompts. This illustrates why matching one reference and minimizing arithmetic error are separate goals.

## Decoder cross-check

The [combined experiment](decoder.jsonl) used the original ORT references from the [64-step decoder test](../DECODER.md). Violations increased from 1,873 to 2,161 at the short prefix and from 685 to 1,007 at the longer prefix. All token choices and cache checks passed. Go full-prefix and cached logits agreed exactly. The strict gate remains open. No runtime changes are enabled by this experiment.

## Reproduce

Use the original decoder fixture, Go 1.26.1, ONNX Runtime 1.32.0 and ONNX 1.24.0. Run from the repository root.

```sh
set -e
tmp=$(mktemp -d)
fixture=/tmp/stories-fixture
git worktree add --detach "$tmp/src" ec422cd
(cd "$tmp/src" && go build -o "$tmp/base" ./tools/benchworker)
git -C "$tmp/src" apply --unidiff-zero "$PWD/benchmarks/rounding/norm.patch"
(cd "$tmp/src" && go build -o "$tmp/wide" ./tools/benchworker && go build -o "$tmp/decode" ./tools/decoder)
export GOMAXPROCS=1 OPENBLAS_NUM_THREADS=1
python3 tools/check_rounding.py "$fixture" "$tmp/base" "$tmp/wide" > "$tmp/results.csv"
mkdir "$tmp/trial"
ln -s "$fixture/4" "$fixture/225" "$tmp/trial/"
PYTHONPATH="tools:${PYTHONPATH:-}" python3 - "$fixture" "$tmp/trial" <<'PY'
from pathlib import Path
import sys
import onnx
from check_rounding import residual_first
for name in ("full.onnx", "fixed.onnx"):
    onnx.save(residual_first(onnx.load(Path(sys.argv[1]) / name)), Path(sys.argv[2]) / name)
PY
taskset -c 0 "$tmp/decode" "$tmp/trial" > "$tmp/decoder.jsonl"
```

The screen reports all variants even when individual logits differ. The final decoder command exits nonzero for the documented FP32 failures.
