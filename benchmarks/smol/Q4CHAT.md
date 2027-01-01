# SmolLM2 chat with Hugging Face's 4-bit file

The browser demo's chat section runs [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) from Hugging Face's own ONNX export, `onnx/model_q4f16.onnx`, unchanged.
- Revision: `12fd25f77366fa6b3b4b768ec3050bf629380bac`
- Size: 117,691,126 bytes
- SHA-256: `9358cd4c…`

The export's weights are 4-bit (`MatMulNBits`). Its activations and key/value cache are declared FP16. goonnx computes them in FP32 and accepts FP32 cache tensors.

## Operators added

The export uses four ONNX Runtime operators goonnx did not have. Each is checked against ONNX Runtime 1.32.0 CPU on small generated graphs (`tools/contrib_fixtures.py`, `TestContrib`), within 1e-5 + 1e-4 × |reference|.

| Operator | Fixtures |
| --- | --- |
| `SimplifiedLayerNormalization` (RMS norm) | last axis; from axis 1 |
| `com.microsoft::SkipSimplifiedLayerNormalization` | with and without bias; outputs 0 and 3 |
| `com.microsoft::RotaryEmbedding` | 3-D and 4-D input, interleaved, partial rotary dimension |
| `com.microsoft::GroupQueryAttention` | prefill with empty cache, one-token decode, three-token chunk, default scale; 9 query and 3 KV heads |

Operators now total 109. `goonnx info` no longer reports implemented `com.microsoft` operators as unsupported.

## Agreement with ONNX Runtime

`TestSmolMatchesORT` (in `demo/session`) prefills the chat prompt "What is the capital of France?" (37 tokens). It then decodes 16 tokens greedily with the growing cache.
- goonnx chose all 16 tokens ONNX Runtime chose, and the same top 5 at the first step.
- ONNX Runtime computes this export in FP16, so logits are compared by rank only.
- Both answer "The capital of France is Paris."

The Go tokenizer matches Hugging Face `tokenizers` 1.0.1 on 30 strings: digits, runs of spaces, newlines, accents, emoji, CJK, Cyrillic, and typed special-token text. Its output includes the chat template's 37 prompt IDs.

## Speed

### Native, single thread

Go 1.27.5, one thread (`SetThreads(1)`, as in the demo), shared AMD EPYC 9V74.

| Step | Before | After |
| --- | ---: | ---: |
| One decoding step, 40 cached tokens | 164 ms | 78 ms |
| `MatMulNBits` share of that step | 153 ms | 68 ms |
| France reply: 7 tokens, with prompt | 6.9 s | 1.4 s |

**The `MatMulNBits` change:** the packed-byte path now reads weights from a table of nibble values. It applies the zero point once per block, as zero point × the block's activation sum, which every output column shares. This reorders sums, so `TestLowBit` now allows 1e-4.

**Template prefix:** the demo runs the system prompt and template opening (30 tokens) once, when the model loads. Each message then processes only its own tokens. Rows are computed independently, so replies are unchanged; `TestChatFrance` checks ONNX Runtime's exact answer.

### In WebAssembly

| Where | France reply (7 tokens) | First token | Rate after it |
| --- | ---: | ---: | ---: |
| Node 22, `GOEXPERIMENT=simd` build | 3.9 s | — | — |
| Headless Chromium, demo page | — | 2.8 s | 3.4 tokens a second |

These are single runs on a shared machine, so read them as rough. The nibble kernel has no WebAssembly SIMD version yet. WebAssembly decoding is about 3.5× slower than native, and is the next thing to speed up.

## Limits

- `GroupQueryAttention` rejects:
  - padded batches (`seqlens_k` must equal past + new − 1);
  - packed QKV;
  - rotary embedding inside the operator;
  - local windows and softcap.
- The demo caps a reply at 128 tokens and prompt plus reply at 512.
- Each message starts a fresh exchange.
- The Cohere Transcribe 2 Nano decoder from the [Earshot](https://robert.wittams.com/posts/earshot/) 4-bit export also needs `com.microsoft::MultiHeadAttention`. Its encoder already loads and runs: 10 s of features in 25 s natively, not yet checked against ONNX Runtime.
