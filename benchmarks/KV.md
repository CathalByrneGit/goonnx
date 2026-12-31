# Causal attention with explicit state

The FP32 com.microsoft Attention operator accepts past at input index 4 and returns present at output index 1 when requested. For batch B, heads N, head dimension D, prefix length P and S new tokens, the input shape is [2,B,N,P,D] and the output cache is [2,B,N,P+S,D]. Index 0 holds keys and 1 holds values. Set unidirectional=1 for causal attention. The legacy spelling is_unidirectional remains accepted. Scale defaults to 1/sqrt(D).

1. Run the initial prompt with past absent or with a zero-length prefix.
2. Keep present for this layer and request. Feed it as past with only the next token or chunk. Use absolute positions starting at P in any upstream position encoding.
3. For an explicit mask, include the prefix in its key dimension. Supported shapes are [B] lengths, [B,P+S] and [B,S,P+S].
4. Discard the state at a request boundary. Multiple continuations may read the same prefix. Each new present owns a full copy.

The row kernel stops at P+q for zero-based query q. No future key contributes. Rotary embedding inside Attention, unequal QKV widths and attention bias are unsupported. This is conventional per-layer state. Cross-layer sharing such as LastKV requires compatible model semantics.

## Fixed-capacity decoding

For a Microsoft Attention node with past_present_share_buffer=1, supply a writable FP32 past of shape [2,B,N,capacity,D] and a single integer past_sequence_length at input index 6. Start at length zero. Present has the same capacity. Only the first P+S tokens are valid. Masks cover the valid length. Calls beyond capacity return an error without evicting tokens.

Example for a graph with one layer and the indicated input names, using the goonnx package as onnx.

```go
past := onnx.NewFloat(2, batch, heads, capacity, headWidth)
length := onnx.NewInt(1)
for _, chunk := range chunks {
    out, err := model.RunWithKVCache(map[string]*onnx.Tensor{
        "x": chunk, "past": past, "past_sequence_length": length,
    })
    if err != nil {
        return err
    }
    past = out["present"]
    length.I[0] += int64(chunk.Shape[1])
    // Consume out["y"] before the next step.
}
```

Run preserves inputs. RunWithKVCache allows appending directly to a graph input when its only reader is that Attention node, the input is not a graph output and its memory does not overlap another input. Otherwise it copies. Always use the returned present. Keep separate storage for each layer and active request. When branching, clone the cache or use Run. A later graph failure may leave writes after the old prefix. Advance length only after success. No state lives on the model.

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


The fixed-capacity variant of tools/check_kv.py uses 16 positions and compares the valid cache prefix and output at every step against the equivalent growing-cache ONNX Runtime model. The Go tests also exercise independent concurrent streams, shared inputs, capacity errors and pointer reuse.

## Allocation cost of a fixed buffer

Run `go test -cpu 1 -run '^$' -bench FixedKV -benchtime 150ms -count 3`. Both variants process the same last token with capacity minus one existing tokens. The benchmark includes graph execution, one layer, width 64, two heads and batch size one. It excludes the initial cache allocation. Values are medians of [three samples](kv-fixed.txt) on the shared EPYC host.

| Capacity | Run bytes/call | Reuse bytes/call | Run µs | Reuse µs |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 68,504 | 2,840 | 53 | 30 |
| 2,048 | 1,066,904 | 18,200 | 848 | 481 |
| 8,192 | 4,261,784 | 67,352 | 4,729 | 2,942 |

Reusing the cache saves a full output buffer each step. The reserved cache still occupies memory and attention still reads the live prefix. Score scratch grows with context length. These timings are exploratory and apply to one synthetic layer.
