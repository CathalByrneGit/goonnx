# SmolLM2 chat decoder check

This supplemental Phase 7 study uses the 135M Instruct Q4F16 ONNX model from the browser demo. It is separate from the six-network family comparison and the [FP32 decoder study](../../smol/README.md). The frozen family baseline lacks operators required by the chat export.

## Method

The merged runtime at 2ea10da ran with either its current lowbit.go or that single file restored from the parent of 9ed199a. This isolates the packed INT4 change. Both versions use the same test and pinned model. The six pairs alternate execution order on one logical CPU of a shared AMD EPYC 9V74, Go 1.26.1, Linux amd64, GOMAXPROCS=1. Each process runs one 37-token prefill and 15 single-token calls. Timing covers Model.Run, excluding model loading, tokenization, sorting and validation. The replay deliberately continues beyond the first stop token to match the [fixed reference](../../../demo/session/testdata/smol_ref.json).

For each pair the report divides the new time by the old time, then takes the geometric mean across pairs. The decode metric uses each process's median single-token time. Maximum time covers only 15 calls and is sensitive to scheduling noise. These measurements do not establish browser speed or long-context performance.

## Reproduce

From the repository root, install the pinned demo fixtures and run the checks. The replay script checks the model SHA-256 and writes CSV to stdout. The independent arithmetic test needs no model download.

```sh
sh demo/models/fetch.sh
go test -count=1 -v -run '^TestSmolPackedINT4$' .
go test -count=1 -run '^TestSmolMatchesORT$' ./demo/session
CPU=0 sh benchmarks/phase7/smolchat/replay.sh > /tmp/smol-steps.csv
```

## Results

The [192 measured calls](steps.csv) include 12 prefills and 180 decode steps. Times below are medians across the six processes per kernel. Paired speedups use the ratios described above.

| Metric | Previous | Packed INT4 | Paired speedup |
| --- | ---: | ---: | ---: |
| Prefill | 8476 ms | 4227 ms | 2.07× |
| Median decode | 237.0 ms | 112.2 ms | 2.17× |
| Slowest decode per process | 309.6 ms | 148.3 ms | 2.13× |

All 12 runs matched ONNX Runtime's first-step top five and all 16 greedy choices. The check rejects nonfinite last-position logits. Rank agreement on this prompt does not establish logit equality or general text quality.

Every step checked the shapes and retained prefixes of all 60 key/value tensors. Each token adds 60 × 3 × 64 FP32 elements, or 46,080 bytes. The live cache payload grew from 1,704,960 bytes at 37 positions to 2,396,160 bytes at 52 positions. This excludes temporary allocations and model memory.

The [arithmetic check](../../../smol_int4_test.go) uses synthetic inputs with a fixed seed, two rows, 32-element blocks and both implicit and packed zero points. The export's four K × N combinations are 576 × 576, 576 × 192, 576 × 1536 and 1536 × 576. The largest absolute difference from independent FP64 accumulation was 2.74e−6, below the 1e−4 test threshold. This measures packed arithmetic error separately from model quantization error.

## Growing cache allocations

The [growth study](growth.csv) compares Run with RunConsumingKVCache on the same loaded model. It uses synthetic past values and a single new token at each length. A warm reference run precedes six alternating pairs. Each measured run starts from reset inputs with the runtime's usual buffer capacity. All 72 calls matched the reference logits and all 60 present tensors element for element.

| Past tokens | Tensors reused | Run bytes | Consuming bytes | Paired time change |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 60 | 3,034,720 | 1,070,560 | +14.1% |
| 127 | 60 | 6,977,792 | 1,081,472 | +2.6% |
| 128 | 0 | 8,945,856 | 8,945,856 | −11.1% |
| 255 | 60 | 12,891,904 | 1,097,344 | −14.0% |
| 256 | 0 | 16,828,032 | 16,828,032 | −0.2% |
| 511 | 60 | 24,720,128 | 1,129,088 | +0.6% |

Bytes are median changes in Go's process-wide TotalAlloc during a call. They measure allocation traffic. Cache payload still grows by 45 KiB per token. Full buffers require new storage at 128 and 256 positions. When capacity permits, the first head stays in place and the two later heads move in reverse order to make room. At 511 positions that moves 15,697,920 bytes of old data instead of copying 23,546,880 bytes.

Time changes are geometric means of paired ratios. The short runs varied even at lengths with no reuse. The +14.1% observation at 37 positions needs a longer dedicated-host replay. These results establish allocation savings only. This study uses the same shared CPU setup as the INT4 replay, with one loaded process for all lengths.

```sh
GOONNX_SMOL_CACHE=demo/models/fetched/smol/model_q4f16.onnx GOMAXPROCS=1 taskset -c 0 go test -count=1 -run '^TestSmolCacheGrowth$' -v .
```

A [40-pair follow-up at 37 positions](growth37.csv) repeated the same test with the length list limited to 37 and the pair count raised to 40. The consuming path ran faster in 21 pairs, with a geometric mean time change of +0.5%. Median times were 106.7 ms for Run and 107.9 ms for the consuming call. All 80 calls matched the reference. The initial +14.1% change did not persist at that magnitude.
