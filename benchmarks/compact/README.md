# Phase 7 compact weights

The loader keeps one byte per eligible INT8 or UINT8 weight plus channel sums. Four-bit projections retain two weights per byte. Multiple readers of the same layout share storage. Raw inline INT4 data bypasses int64 expansion. Other eligible integer tensors can still expand temporarily during loading. The existing preparation budget covers additional copies. A replacement for the only weight payload does not consume that budget.

An initializer remains a normal tensor if it is a graph output or has a reader requiring another layout. The loader skips this optimization for graphs containing If because branch captures can be implicit. Dynamic inputs and the public Tensor API are unchanged.

Heap profiling also found that small tensor attributes could keep the entire original protobuf alive. Live nodes now own their tensor attribute bytes, and discarded nodes are cleared from the backing array. Both changes contribute to the results below.

## Results

| Median across seeds 42–44 | Baseline | Compact | Reduction |
| --- | ---: | ---: | ---: |
| Live Go heap | 140.07 MiB | 52.53 MiB | 62.5% |
| Peak process memory | 149.40 MiB | 111.26 MiB | 25.5% |
| Incremental peak | 145.95 MiB | 107.85 MiB | 26.1% |

All eight cases passed against ONNX Runtime. The maximum absolute difference between the two Go workers was zero for every case.

The [raw results](checks.txt) compare the same mixed-precision MiniLM export on revision 496c37e and the compact loader. Each process used Go 1.26.1, one worker pinned to CPU 0, and a fresh model load. HeapAlloc was sampled after a forced GC before inputs were loaded. Incremental peak is Linux VmHWM after inference minus the value before loading. Compute this difference per process before taking medians. These memory runs include a forced GC and provide no inference latency claim.

The fixture uses symmetric 32-element groups for 36 INT4 projections and retains floating-point embeddings. The reference is ONNX Runtime running the same quantized model. This checks execution fidelity. It does not measure embedding quality relative to FP32. Inputs are synthetic. Five smaller operator cases exercise INT8, UINT8 and INT4. Separate Go tests cover all 256 packed byte values and 16 zero points with both direct and lookup decoding.

Each result line lists fixture, seed, worker, status, maximum absolute error against ONNX Runtime, live heap bytes, peak KiB and initial KiB. Paired lines compare the Go outputs directly.

## Reproduction

Use the [Linux comparison setup](../../COMPETITIVE.md#reproduction-on-linux) with the original FP32 MiniLM and operator fixtures. Copy the instrumented worker into the baseline worktree so both builds use the same measurement code.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 496c37e
cp tools/benchworker/main.go "$tmp/base/tools/benchworker/"
(cd "$tmp/base" && go build -o "$tmp/before" ./tools/benchworker)
go build -o "$tmp/after" ./tools/benchworker
python3 tools/quantize_fixture.py bench-inputs/minilm.onnx "$tmp/int4.onnx"
taskset -c 0 python3 tools/check_compact.py "$tmp/before" "$tmp/after" bench-inputs "$tmp/int4.onnx"
```
