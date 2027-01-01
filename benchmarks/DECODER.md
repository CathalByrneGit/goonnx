# TinyStories decoder validation

This experiment uses the [TinyStories-1M checkpoint](https://huggingface.co/roneneldan/TinyStories-1M) with learned token and position embeddings, eight GPT-Neo layers, 16 heads, width 64, pre-normalization, residuals, tanh GELU and a tied 50,257-token output head. Only the last position goes through the vocabulary projection. Both graphs use unscaled dot products. The four local layers see the same history as the global layers up to 256 positions. **Do not extend this export beyond 256 positions** without implementing local attention masks.

The fixture builder checks the checkpoint SHA-256 and reads its numeric ZIP members directly. The repository contains no weights. The test compares two exports of the same model. It does not independently validate the conversion against Transformers.

## Correctness

ONNX Runtime 1.32.0 recomputed the entire prefix for each greedy choice. The test starts with four prompt IDs and also checks a 225-token continuation from that stream. These are related contexts. Each produces 32 choices, ending at input lengths 35 and 256. Go feeds back its own highest-scoring token and checks the full vocabulary and all live keys and values after every call.

- All 64 greedy choices matched. All cache values passed the FP32 check against ONNX Runtime.
- The two Go cache modes gave identical logits and live cache values across all four alternating rounds. Go full-prefix recomputation gave identical logits to cached Go decoding.
- **The strict cross-runtime logit check failed.** At the existing tolerance of 1e-5 absolute plus 1e-4 relative, 1,873 of 1,608,224 logits exceeded tolerance in the short run and 685 in the longer run. The maximum absolute errors were 0.000116 and 0.000063 respectively. Full-prefix Go reproduced both discrepancies. The [layer trace](trace/README.md) found accumulated differences and no isolated operator failure on four sampled prefixes.

## Decode measurements

| Initial tokens | Mode | Median ms | P95 ms | Bytes per step |
| ---: | --- | ---: | ---: | ---: |
| 4 | Run | 5.18 | 13.55 | 1,375,281 |
| 4 | RunWithKVCache | 3.22 | 6.72 | 325,681 |
| 225 | Run | 8.85 | 20.84 | 1,381,888 |
| 225 | RunWithKVCache | 5.02 | 10.11 | 332,288 |

[Raw results](decoder.jsonl) cover four alternating pairs in one process on a shared AMD EPYC 9V74, Go 1.26.1, one worker pinned to CPU 0. Time covers the Go graph call only. Each round measures 31 single-token steps after prefill. The median is the median of round medians and p95 pools all 124 calls. Allocated bytes are the median per-round allocation rate over the decode loop, excluding initial cache reservation. Both modes start with 1 MiB of KV storage. Run allocates a fresh 1 MiB cache on every step, plus tensor metadata. The host is noisy and these samples do not meet dedicated-host release criteria.

## Reproduction

Use the Python dependencies for the [KV tests](KV.md) and a fresh fixture directory. The supplied checkpoint must match SHA-256 07f9609ea882b8163ff3b23d40e2b82cb715d409631beb15c84b164f3877dae7.

```sh
python3 tools/check_decoder.py /path/to/pytorch_model.bin /tmp/stories-fixture
go build -o /tmp/decoder ./tools/decoder
GOMAXPROCS=1 taskset -c 0 /tmp/decoder /tmp/stories-fixture > decoder.jsonl
```

The checker exits nonzero after emitting the measurements if the tolerance check fails. Any token, shape, cache ownership or inter-run equality failure interrupts the run.
