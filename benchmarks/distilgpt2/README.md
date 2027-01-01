# DistilGPT2 decoder validation

We tested [DistilGPT2](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa) as a second pretrained decoder after [TinyStories](../DECODER.md). This GPT-2 model has six layers, 12 heads of width 64, learned positions and a tied vocabulary projection. Both ONNX exports reference numeric ranges of one local safetensors file. No checkpoint is committed.

## Correctness

ONNX Runtime 1.32.0 recalculated each full prefix. Go ran full prefixes, ordinary fixed-capacity attention and in-place cache updates. Each prompt generated eight greedy choices. The two prompts began with four and eleven tokens. Only 18 input positions were exercised at most. Cache capacity was 256.

- All 16 choices matched and all 804,112 distinct output positions passed the existing FP32 check against ORT. Every live cache value passed as well.
- The two Go caching modes produced identical outputs and cache contents. Go full-prefix logits differed from incremental ones by at most 6.87e-5, within tolerance. The largest full-prefix Go versus ORT absolute difference was 3.21e-4.
- This validates the exported graphs against one another. It does not independently validate the conversion against Transformers or establish long-context accuracy.

## Why the two models differ

The gate allows absolute error of 1e-5 plus 1e-4 times the absolute reference value. None of the sampled DistilGPT2 logits had magnitude below one. TinyStories had 104,758 such logits out of 3,216,448. A constant offset can change relative error without changing softmax probabilities.

We therefore also record total variation distance, half the sum of absolute differences between the two next-token probability vectors computed with stable FP64 softmax. This is diagnostic only. The strict gate is unchanged.

| Cached Go versus full ORT | Logits outside tolerance | Maximum probability distance |
| --- | ---: | ---: |
| [DistilGPT2](decoder.jsonl) | 0 | 1.603e-5 |
| [TinyStories](tinystories.jsonl) | 2,558 | 9.974e-6 |

The different prompts and sample counts limit cross-model comparisons. TinyStories still fails the original gate.

## Fixed-buffer costs

Four alternating pairs on one worker pinned to CPU 0, Go 1.26.1 on a shared AMD EPYC 9V74. Each round measures seven single-token graph calls after prefill. The median is taken over four round medians and p95 pools 28 calls. Allocation rates are medians over decode loops, excluding the initial 9 MiB cache. Both modes reserve this storage.

| Initial tokens | Mode | Median ms | P95 ms | Bytes allocated per step |
| ---: | --- | ---: | ---: | ---: |
| 4 | Run | 67.70 | 95.63 | 9,863,012 |
| 4 | RunWithKVCache | 64.49 | 85.80 | 425,060 |
| 11 | Run | 62.25 | 87.34 | 9,863,341 |
| 11 | RunWithKVCache | 46.01 | 73.50 | 425,389 |

The allocation reduction is consistent with saving one complete cache copy per step. The short, noisy timing samples do not establish deployment speedups.

## Reproduce

Use Python 3.11 or newer, NumPy, ONNX 1.24.0 and ONNX Runtime 1.32.0. Supply the linked revision's model.safetensors. The fixture builder verifies its SHA-256 digest and copies it into a fresh directory. From the repository root run

```sh
python3 tools/check_distilgpt2.py /path/to/model.safetensors /tmp/distil-fixture
go build -o /tmp/decoder ./tools/decoder
GOMAXPROCS=1 taskset -c 0 /tmp/decoder -distilgpt2 /tmp/distil-fixture > decoder.jsonl
```

For the cross-check use the original TinyStories fixture. This command writes the diagnostics and exits nonzero for the documented logit failures.

```sh
GOMAXPROCS=1 taskset -c 0 /tmp/decoder -rounds 1 /tmp/stories-fixture > tinystories.jsonl
```
