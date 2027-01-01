# Chat with SmolLM2 in the browser demo

## Intent

Show goonnx running a real language model in a browser tab, beside the digit, text and own-model sections. The smallest SmolLM, SmolLM2-135M-Instruct (Apache-2.0), is the model. This also makes goonnx run Hugging Face's ready-made ONNX exports of Llama-family models, which use four ONNX Runtime operators goonnx lacks today.

## Goals

- The engine runs `HuggingFaceTB/SmolLM2-135M-Instruct/onnx/model_q4f16.onnx` (118 MB, 4-bit weights) unchanged.
- Four new operators, checked against ONNX Runtime:
  - `com.microsoft::GroupQueryAttention`
  - `com.microsoft::RotaryEmbedding`
  - `com.microsoft::SkipSimplifiedLayerNormalization`
  - `SimplifiedLayerNormalization`
- `goonnx info` and `Inspect` report Microsoft operators goonnx implements as supported. Today it calls every Microsoft operator unsupported.
- The demo page gets section 4, **"Chat with a small language model"**:
  - **Load the model, 118 MB**, with a progress bar. The model downloads from Hugging Face only when pressed.
  - A prompt box and **Send**.
  - The reply appears token by token, with tokens per second.
  - **Stop**. Replies are capped at 128 new tokens.
  - A plain note that a 135M model is small and often wrong.
- A byte-level BPE tokenizer and the SmolLM2 chat format in Go, matching Hugging Face's tokenizer on test strings.
- Chat runs in the model worker (the "lab"), so digits and text keep working during a reply.

## Non-goals

- Other models, a model picker, sampling settings, or conversation memory beyond the current exchange.
  - Proposed: each Send starts a fresh exchange with the system prompt.
- Several threads, WebGPU, or hosting model files ourselves.
- Running the INT8 variant (it also needs DynamicQuantizeLinear).

## Anti-goals (failure even if it works)

- Anything the visitor types leaving the tab.
- The page freezing during generation.
- Presenting the model's output as reliable.
- Speed shown as anything but "in this browser, on one thread".

## Constraints

- No new module in `go.mod`, and the `go 1.24.0` line stays. Plain web files, no framework, CDN or web fonts.
- Hugging Face serves the model with `Access-Control-Allow-Origin` for the Pages address. It redirects to a CDN, and `fetch` follows the redirect.
- The privacy line becomes: *"Everything runs in this tab on one thread. The chat model is downloaded from Hugging Face; your drawings, images, models and messages are never uploaded."*
- Memory stays within a browser tab.
  - Weights are kept compact.
  - The KV cache is FP32: 30 layers × 2 × 3 heads × 64 × 4 bytes ≈ 46 KB per token.
  - Prompt plus reply is capped at 512 tokens.
- Existing browser tests keep passing. "No network after load" now excludes the chat model, which downloads only on request.

## Approaches

| Approach | Trade-off | Decision |
| --- | --- | --- |
| Add the four ONNX Runtime operators, and run Hugging Face's own 4-bit file fetched from Hugging Face | Real engine work, but runs files other people use, with no hosting | **Chosen by the owner** |
| Quantize the repo's own standard-operator export to 4 bits and host it | No engine change, but about 100 MB to host, which is over the GitHub Pages single-file cap, and a file nobody else uses | Rejected |
| INT8 variant (137 MB) | Also needs DynamicQuantizeLinear; larger | Rejected |

## Decided how

- Model file: `model_q4f16.onnx` at a pinned Hugging Face revision, checked by SHA-256 after download. The tokenizer comes from the same revision.
- Generation is greedy. It stops at `<|im_end|>`, `<|endoftext|>`, the token cap, or **Stop**.
  - Stop ends the lab worker, as today. The model stays in memory in the page and is sent again, so it isn't downloaded twice.
- The prompt is prefilled in one call. Then one token per call, feeding the present KV tensors back as past.
- Each token is posted to the page as it is generated: a worker `progress` message, then a final `result`.
- Session API in Go, testable natively: `LoadChat(model, tokenizer []byte)`, then a generate call that reports each piece of text.

## Left to the builder

- The exact operator semantics (attributes, optional inputs, cache layout), from the ONNX Runtime contrib operator specs. Verify them numerically against ONNX Runtime on small generated graphs and on the real model's logits.
- How tokens stream out of Go, within the worker protocol: `progress` messages carrying text.
- Layout details of section 4 within the existing page style.
