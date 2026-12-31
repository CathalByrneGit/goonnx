# Causal attention with explicit state

The FP32 com.microsoft Attention operator accepts past at input index 4 and returns present at output index 1 when requested. For batch B, heads N, head dimension D, prefix length P and S new tokens, the input shape is [2,B,N,P,D] and the output cache is [2,B,N,P+S,D]. Index 0 holds keys and 1 holds values. Set unidirectional=1 for causal attention. The legacy spelling is_unidirectional remains accepted. Scale defaults to 1/sqrt(D).

1. Run the initial prompt with past absent or with a zero-length prefix.
2. Keep present for this layer and request. Feed it as past with only the next token or chunk. Use absolute positions starting at P in any upstream position encoding.
3. For an explicit mask, include the prefix in its key dimension. Supported shapes are [B] lengths, [B,P+S] and [B,S,P+S].
4. Discard the state at a request boundary. Multiple continuations may read the same prefix. Each new present owns a full copy.

The row kernel stops at P+q for zero-based query q. No future key contributes. Shared mutable buffers, rotary embedding inside Attention, unequal QKV widths, attention bias and separate past_sequence_length are unsupported. This is conventional per-layer state. Cross-layer sharing such as LastKV requires compatible model semantics.

## Verification

Run from the root with NumPy, ONNX and ONNX Runtime installed.

```sh
go build -o /tmp/kvworker ./tools/benchworker
python3 tools/check_kv.py /tmp/kvworker
go test -cpu 1 -run '^$' -bench AttentionLastToken -benchtime 200ms -count 3
```

With ONNX Runtime 1.32.0 the two-batch, four-head test carried independent caches through chunks of 5, 1, 3, 3 and 1 tokens. It included a masked position and custom scale. All outputs and cache slices matched both incremental and full-prefix references within the test tolerances. Maximum absolute differences against the incremental reference were 5.96e-8 for output and 1.20e-7 for cache.

## Cost of the final token

One synthetic layer, batch 1, width 64, two heads, Go 1.26.1 on a shared AMD EPYC 9V74. Three single-worker samples in microseconds per operation.

| Work | Samples | Allocated bytes per call |
| --- | --- | ---: |
| Recompute all 128 tokens | 2072, 2373, 2758 | 99,880 |
| Read 127 cached tokens and process one | 33, 53, 96 | 68,104 |

Both cases return present. The cached case excludes building the prefix and includes copying it to the new output. The cache alone consumes 65,536 bytes. Copy costs grow linearly with context length. These results cover different amounts of work in one operator and do not estimate whole-model throughput.
