# FP32 grouped-query attention

Standard ONNX Attention maps contiguous groups of query heads directly to each KV head. It accepts rank-three inputs with explicit head counts or rank-four inputs with separate heads. Past and present K/V are paired rank-four tensors. Each requested present cache copies the prefix and appends the new rows. Fixed buffers remain specific to Microsoft Attention.

Boolean and additive FP32 masks must broadcast to the full score shape. Short masks requiring padding, nonpad_kv_seqlen, score outputs, window attributes and alternate softmax precision are unsupported.

## Correctness

All 32 synthetic cases passed against ONNX Runtime CPU and an independent NumPy implementation that repeats KV heads. Maximum absolute output errors were 1.20e-7 and 6.53e-8 respectively (rounded up). All three outputs were checked with absolute tolerance 1e-5 and relative tolerance 1e-4.

Eight query heads used 1, 2, 4 or 8 KV heads in both layouts. Each configuration covered causal prefill and additive masks at opset 23, plus causal decoding with seven cached positions and boolean masks at opset 24. Go tests also compare incremental chunks of 3, 1, 4 and 1 tokens with a full causal pass using different key and value widths.

## Single-token decode

AMD EPYC 9V74, one Go CPU, median of three short runs. Batch one, eight query heads of width 64, 1,023 cached positions plus one new token. All KV heads contain identical data to isolate storage and copying costs.

| KV heads | Present K+V payload | Allocated bytes/op | Median ms/op |
| ---: | ---: | ---: | ---: |
| 8 | 4 MiB | 4,205,320 | 4.22 |
| 2 | 1 MiB | 1,059,592 | 2.25 |
| 1 | 512 KiB | 535,304 | 1.20 |

Timings varied on the shared machine. These figures measure a single operator including cache growth. Real decoder throughput remains unverified. Head sharing must come from the model architecture. Arbitrary independent heads cannot be discarded without changing results.

## Reproduce

Install numpy, onnx and onnxruntime with opset 24 support.

```sh
go build -o /tmp/gqa-worker ./tools/benchworker
python3 tools/check_gqa.py /tmp/gqa-worker
go test -cpu 1 -run GQA -bench GQADecode -benchtime 150ms -count 3
```
