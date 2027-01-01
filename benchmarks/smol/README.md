# SmolLM2 growing-cache check

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) has 30 layers, nine query heads and three KV heads of width 64. The exporter widens the pinned BF16 weights to FP32 and constructs two opset 23 graphs. Only the incremental graph has past inputs and present outputs. The exporter implements Llama rotary embeddings, RMS normalization, SwiGLU and a tied output projection. Both graphs share the exporter, so this checks execution against ONNX Runtime, without independently verifying the export against Transformers.

ONNX Runtime CPU 1.32.0 selects eight greedy tokens per deterministic input ID sequence. Both Go paths replay those same prefixes. Each comparison covers 393,216 logits per prompt. A violation means absolute error exceeds 1e-5 + 1e-4 × |reference|. The runner exits nonzero on any violation or token disagreement.

## Trailing-row fix

[Updated results](tail.jsonl) show exact cached vs full-prefix Go agreement across all 786,432 logits. The first difference before the fix appeared at the fifth input token in layer 9 (zero-based), gate projection MatMul x434, width 576 to 1,536. The full prefix used a scalar loop for the fifth row after a block of four. Decoding used a fused SIMD multiply-add. The dynamic GEMM now uses the single-row SIMD path for leftover rows on complete 16-column panels when overwriting the output. Accumulation and partial panels retain their previous behavior.

Both paths matched all 16 greedy choices. Each still fails the ORT gate on the same 25 of 393,216 short-prompt logits. The long prompt passes. The maximum short-prompt absolute error is 0.0000687. This closes the internal discrepancy only.

All [18 network checks](regression.csv) passed after the change using the same seeds and model hashes as the [Phase 6 baseline](../phase6-accuracy.csv). These are accuracy checks only.

For a 576 × 576 weight matrix on an AMD EPYC 9V74, five 100 ms samples per shape gave the following median microseconds per call. Controls with 4 and 8 rows have no trailing rows. Their variation illustrates the noise on this shared host. The five- and seven-row improvements apply to this microbenchmark only.

| Rows | Before | After |
| ---: | ---: | ---: |
| 4 | 172 | 198 |
| 5 | 671 | 229 |
| 7 | 1,355 | 429 |
| 8 | 213 | 198 |

Run the following after exporting the fixture. The trace compares the newest token at each sequence-shaped intermediate in the cached graph, using empty past for the full prefix.

```sh
GOONNX_SMOL=/tmp/smol go test -cpu 1 -run '^TestSmolTrace$'
go test -cpu 1 -run TestGEMMTail -bench GEMMTail -benchtime 100ms -count 5
```

## Original default build

| Initial tokens | Wrong choices | Full vs ORT violations | Cached vs ORT violations | Cached vs full violations | Full median | Cached median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 38 | 25 | 4 | 345 ms | 85 ms |
| 64 | 0 | 0 | 0 | 0 | 724 ms | 111 ms |

[Raw results](default.jsonl) include maximum absolute error, maximum total variation distance and nanosecond samples. Cached vs ORT probability distance stayed below 0.0000066. The short case failed the strict gate despite matching every token.

These single-thread Go 1.26.1 measurements exclude prefill and include seven model calls per path, always full first, on a shared Linux amd64 machine. They compare cached decoding with recomputing the entire prefix. Both use grouped-query attention. Timing ratios are exploratory and do not isolate the effect of sharing heads.

## Pure Go control

[Pure Go results](purego.jsonl) show exact cached and full-prefix agreement on both prompts. Both paths matched every token but exceeded tolerance against ORT on the same 58 short-prompt logits. The default build’s four internal violations therefore warrant a comparison of single-row and batched arithmetic. This experiment does not identify a specific kernel. Keep the existing tolerance.

## Reproduce

Install numpy, onnx and onnxruntime with opset 23 support. Use a fresh output directory. Position tables cover 256 positions. Weights and generated models stay outside the repository.

```sh
curl -fL https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/model.safetensors -o /tmp/smol.safe
python3 tools/check_smol.py /tmp/smol.safe /tmp/smol
go run ./tools/decoder -smol /tmp/smol
go run -tags purego ./tools/decoder -smol /tmp/smol
```

The exporter verifies SHA-256 before reading the checkpoint. The two decoder commands are independent diagnostics. Run each even if the other reports a failed gate.

## Short-prompt replay after the trailing-row fix

The [checkpoint measurements](replay.csv) cover the eight short prefixes of lengths 4–11. The script confirms that exposing 101 additional ORT outputs preserves the original reference logits exactly. Each row aggregates all positions across those prefixes. All comparisons retain the original absolute and relative tolerances.

- **Natural** runs Go normally. The first residual outside tolerance is x206 in layer 4 (zero-based). The final normalized input x1329 passes, but projecting it produces 25 violations among 393,216 logits.
- **Residual** replaces each residual output and the final normalized vector with the ORT value after measuring it. Six of 60 residuals still exceed tolerance, in attention layer 17 and feed-forward layers 20, 24, 27, 28 and 29. The output projection passes on identical inputs.
- **Selected** additionally restores intermediate tensors within those six sublayers. The layer 17 attention operation passes with matched Q/K/V. Only x1321, the last feed-forward down projection, exceeds tolerance. Unobserved operations inside each interval can still accumulate error.

The [eight x1321 entries](dots.csv) repeat a single dot product at token zero, column 251. Against FP64 accumulation of the same FP32 inputs, Go differs by 1.55e-6 and ORT by 2.21e-5. This position cannot affect the reported last-token logits because the last attention operation has already run. The data support accumulated rounding as a contributor. They do not establish the cause of each logit failure.

As a [control](ort_control.csv), disabling ORT graph optimizations alone changed four logits beyond tolerance relative to default ORT 1.32.0 while preserving all eight token choices. Keep the 25 Go violations open. The diagnostic reports measurements and does not replace the strict decoder check.

After generating the fixture, run the following. The verbose test emits trace rows and FP64 dot-product checks for selected MatMul violations.

```sh
python3 tools/trace_smol.py /tmp/smol
GOONNX_SMOL_REPLAY=/tmp/smol go test -count=1 -cpu 1 -run '^TestSmolReplay$' -v
```

## Independent FP64 decoder

The [NumPy decoder](../../tools/smol_fp64.py) reads the original BF16 checkpoint directly. It computes all 30 layers with FP64 arithmetic, explicitly repeats KV heads, and evaluates eight successive prefixes together under a causal mask. A separate pass with the suffix removed checks the first prediction to absolute tolerance 1e-10. This is a higher-precision numerical reference for the same weights and token sequences.

The primary comparison rounds RoPE constants and RMSNorm epsilon to match storage in the exported graph. Recomputing those constants in FP64 gave the same violation counts. Both runtimes matched the FP64 greedy choice at all 16 positions.

| Initial tokens | Go mean absolute error | ORT mean absolute error | Go vs FP64 violations | ORT vs FP64 violations |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 9.32e-6 | 5.11e-6 | 5 | 6 |
| 64 | 1.16e-5 | 5.65e-6 | 0 | 0 |

Each row covers 393,216 logits. ORT has lower average and maximum error for both prompts. The violation count depends on each reference magnitude, so it can favor a different runtime.

Of the original 25 Go vs ORT disagreements, both passed against FP64 on 17, only Go failed on three, only ORT failed on four, and both failed on one. Go was closer on 10 and ORT on 15. Two values can each fall within tolerance of FP64 while differing by more than the tolerance from each other. The strict cross-runtime check remains open.

[Aggregate results](fp64.csv) and [all positions exceeding any of the three comparisons](disagreements.csv) use the original 1e-5 absolute and 1e-4 relative tolerances. The per-position file uses zero-based vocabulary indices. Both files include both constant modes.

After exporting the fixture, run the Go command first. It writes both output arrays before returning a failing status for the known strict comparison. Run the independent comparison separately once both files are present.

```sh
go run ./tools/decoder -smol -dump-logits /tmp/smol
OPENBLAS_NUM_THREADS=1 python3 tools/smol_fp64.py /tmp/smol.safe /tmp/smol /tmp/smol-report
```

## BF16 retained-cache pilot

This test-only Phase 8 experiment packs all 60 present tensors to BF16 between calls, rounding to nearest with ties to even. It expands each past tensor to FP32 before calling the unchanged graph. The reference keeps FP32 throughout. The test replays identical ORT token IDs, alternating execution order each step. Timing includes conversion, feed construction, model execution and output storage. It excludes logit comparison.

[Raw measurements](bf16.csv) cover the original and additional seeded prompts from the [accumulation study](ACCUMULATION.md). The four initial prefill calls used empty past and agreed exactly. Across the 28 subsequent predictions, BF16 preserved all greedy choices. Median probability total variation distance was 0.00195 with a maximum of 0.00397. However, 1,142,267 of 1,376,256 logits exceeded the FP32 comparison threshold. Greedy agreement alone does not establish quality for longer sequences or sampling.

Retained cache payload per token fell from 46,080 to 23,040 bytes. At 71 positions this is 3,271,680 versus 1,635,840 bytes. These counts exclude allocator overhead, temporary FP32 tensors and weights. Peak memory was not measured. The median of paired BF16 / FP32 decode times was 1.056 on this shared host. Keep this conversion path test-only. A follow-up should read BF16 directly during attention and measure peak memory and quality on longer streams.

Run from the repository root after exporting the SmolLM2 fixture. The second fixture uses the same seed as the accumulation study.

```sh
PYTHONPATH=tools python3 -c 'from pathlib import Path; from smol_accum import fixtures; fixtures(Path("/tmp/smol"), Path("/tmp/smol-held"))'
for folder in /tmp/smol /tmp/smol-held; do
  GOONNX_BF16_STUDY="$folder" go test -cpu 1 -count=1 -run TestBF16CacheStudy -v ./tools/decoder
done
```
