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
