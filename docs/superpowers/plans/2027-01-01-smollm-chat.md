# SmolLM2 Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** goonnx runs Hugging Face's `SmolLM2-135M-Instruct` 4-bit ONNX file unchanged, and the browser demo gets a chat section that streams its replies.

**Architecture:**
- Four ONNX Runtime contrib operators join the engine. Each is checked against ONNX Runtime 1.32 on small generated graphs, then on the real model's logits and greedy tokens.
- A byte-level BPE tokenizer and the chat loop live in `demo/session`, pure Go and tested natively.
- The WebAssembly bridge streams each token to the lab worker as a `progress` message. The page adds section 4.

**Tech Stack:**
- Go 1.24+ (toolchain 1.27.5), `GOOS=js GOARCH=wasm`.
- Plain JS, CSS and HTML.
- Playwright 1.63.
- For fixtures only: Python `onnx`, `onnxruntime` 1.32.0 and `tokenizers` 0.x, in `$S/venv`.

**Spec:** `docs/superpowers/specs/2027-01-01-smollm-chat-design.md`

## Global Constraints

- No new module in `go.mod`. The `go 1.24.0` line stays. Tests pass on Go 1.24.0 and 1.27.5, with and without `-tags purego`, and under `make test-wasm`.
- No framework, CDN or web fonts on the page.
- Model: `https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/onnx/model_q4f16.onnx`
  - SHA-256: `9358cd4ce037c304621f8c194a525607ae7c5ea73239fcae4c21bd02f2e34ff7`
  - Size: 117,691,126 bytes
- Tokenizer: the same revision's `tokenizer.json`
  - SHA-256: `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`
- Greedy decoding. Stop tokens: `<|im_end|>` (id 2) and `<|endoftext|>` (id 0).
- Reply cap: 128 new tokens. Prompt plus reply cap: 512 tokens.
- System prompt, verbatim from the chat template: `You are a helpful AI assistant named SmolLM, trained by Hugging Face`
- Privacy line, verbatim: *"Everything runs in this tab on one thread. The chat model is downloaded from Hugging Face; your drawings, images, models and messages are never uploaded."*
- Section title: **"Chat with a small language model"**. Button labels:
  - **Load the model, 118 MB**
  - **Send**
  - **Stop**
- Nothing the visitor types leaves the tab. The page never freezes. Output is never presented as reliable.

## Review Focus

1. **A prompt longer than the 512-token budget.** Expect a plain error before any model call, not an out-of-memory crash. Test: `TestChatPromptTooLong` (Task 6).
2. **Stop during the prompt prefill, or between tokens.** Generation ends within one token. The model stays loaded, and the next Send works. Tests: `TestChatStop` (Task 6) and the `chat stop` e2e test (Task 8).
3. **The download fails, or is corrupted mid-way** (wrong SHA, or an HTTP error). Expect a plain message with **Load the model** offered again, and nothing half-loaded. Test: the `chat bad download` e2e test (Task 8).
4. **Text the tokenizer finds awkward:** emoji, accents, CJK, digits, runs of spaces, newlines, and literal `<|im_start|>` typed by the visitor. It must round-trip, and special-token text typed by the visitor must not become control tokens. Tests: the golden cases in `TestTokenizerMatchesHF` and `TestTokenizerTypedSpecials` (Task 5).
5. **Tokens that split a UTF-8 character.** Streamed text never shows half a character; pieces are emitted only at complete UTF-8 boundaries. Test: `TestStreamUTF8Boundaries` (Task 6).

---

### Task 1: Report implemented Microsoft operators as supported

**Files:**
- Modify: `inspect.go` (lines ~55–70: the unsupported check)
- Test: `inspect_test.go`

**Interfaces:**
- Produces: `Inspect` lists a domain operator as unsupported only if `registry[domain+"::"+op]` is missing.

- [ ] **Step 1: Write the failing test.** `TestInspectContribSupported`: build a tiny model with one `com.microsoft::MatMulNBits` node, reusing the existing low-bit test fixture builder if there is one. Assert `info.Compatible == true` and that `info.Unsupported` does not contain `com.microsoft::MatMulNBits`. A second node `com.microsoft::Nope` must be listed as unsupported.
- [ ] **Step 2: Run it.** `go test -run TestInspectContribSupported .` Expected: FAIL.
- [ ] **Step 3: Fix the check.** It currently tests `n.Domain != ""` after the registry lookup. Look up the combined key instead, treating `ai.onnx` as the default domain, the same way `graph.go:248` does.
- [ ] **Step 4: Run it, plus `go test ./...`.** Expected: PASS.
- [ ] **Step 5: Commit.** Message: `inspect: count implemented contrib operators as supported`.

### Task 2: RMS normalization (`SimplifiedLayerNormalization`, `com.microsoft::SkipSimplifiedLayerNormalization`)

**Files:**
- Create: `ops_rmsnorm.go`, `tools/contrib_fixtures.py`
- Create: `testdata/contrib/*.onnx` and `*.npz`-style `.npy` pairs
- Test: `ops_contrib_test.go`

**Interfaces:**
- Produces:
  - `tools/contrib_fixtures.py` writes `testdata/contrib/<name>.onnx` plus `<name>_in<i>.npy` and `<name>_out<j>.npy`, with outputs from ORT 1.32 CPU.
  - `TestContrib` runs every fixture, feeding inputs by the graph's input order, and compares each output within `1e-5 + 1e-4*|ref|`.
  - Tasks 3 and 4 add fixtures to the same script and get tested by the same test.

- [ ] **Step 1: Write the fixture script and cases.** Run it with `$S/venv/bin/python -I tools/contrib_fixtures.py`. Seeded random inputs.
  - `rms_basic`: x `[2,3,8]`, gamma `[8]`, epsilon 1e-5, axis -1.
  - `rms_axis`: axis 1 on `[2,4,3]`, normalizing over the last two axes.
  - `skip_rms`: x and skip `[1,5,16]`, gamma `[16]`. Outputs are 0 (normalized) and 3 (sum x+skip). Outputs 1 and 2 are empty names.
  - `skip_rms_bias`: as `skip_rms`, plus optional input 3 `bias [16]`.
- [ ] **Step 2: Write `TestContrib`.** Run it. Expected: FAIL with an unsupported-operator load error.
- [ ] **Step 3: Implement the operators in `ops_rmsnorm.go`.**
  - `y = x / sqrt(mean(x², over axes ≥ axis) + eps) * gamma`, accumulated in float64 like `LayerNormalization` does here.
  - The skip variant computes `s = x + skip (+ bias)`, writes `s` to output 3 when named, and normalizes `s` into output 0.
  - Reject `stash_type` other than 1, and shape mismatches, with errors.
  - Register `SimplifiedLayerNormalization` and `com.microsoft::SkipSimplifiedLayerNormalization`.
- [ ] **Step 4: Run `go test -run TestContrib .` and `-tags purego`.** Expected: PASS.
- [ ] **Step 5: Commit.** Include the fixtures and script. Message: `ops: RMS normalization and its skip variant`.

### Task 3: `com.microsoft::RotaryEmbedding`

**Files:**
- Create: `ops_rotary.go`
- Modify: `tools/contrib_fixtures.py`, `testdata/contrib/`

**Interfaces:**
- Consumes: the Task 2 fixture harness.
- Produces: the registered operator.

- [ ] **Step 1: Add fixtures.** Inputs are `x`, `position_ids int64`, `cos_cache [max_pos, rot/2]` and `sin_cache`.
  - `rope_3d`: x `[1,4,2*64]` (3-D, `num_heads=0`, so the head size comes from `cos_cache` width ×2 = 64). Position ids `[[3,4,5,6]]`, not interleaved.
  - `rope_partial`: x `[2,3,4*16]`, `num_heads=4`, `rotary_embedding_dim=8`, with a cos cache width of 4. Only the first 8 of each head's 16 values rotate.
  - `rope_interleaved`: as `rope_3d` with `interleaved=1`.
  - `rope_4d`: x `[1,2,3,8]` in the BNSH layout, i.e. `[batch, heads, seq, head]`.
- [ ] **Step 2: Run `TestContrib`.** Expected: the new cases FAIL.
- [ ] **Step 3: Implement the rotation in `ops_rotary.go`.** Within each head's first `rot` values, pair `(i, i+rot/2)`, or `(2i, 2i+1)` if interleaved:
  - `a' = a*cos − b*sin`
  - `b' = b*cos + a*sin`
  - `cos` and `sin` come from `cache[pos][i]`.
  - Values past `rot` copy through.
  - A position id ≥ `max_pos` is an error.
  - Also accept a 1-element `position_ids` as an offset, per the ORT spec.
- [ ] **Step 4: Run it.** Expected: PASS.
- [ ] **Step 5: Commit.** Message: `ops: rotary embedding`.

### Task 4: `com.microsoft::GroupQueryAttention`

**Files:**
- Create: `ops_gqa.go`
- Modify: `tools/contrib_fixtures.py`, `testdata/contrib/`

**Interfaces:**
- Consumes: the Task 2 harness. Reuse the softmax and dot-product helpers in `ops_attention.go` where they fit.
- Produces: the registered operator. Inputs 0–6:
  - query `[B,S,Nq*H]`
  - key and value `[B,S,Nkv*H]`
  - past_key and past_value `[B,Nkv,P,H]`
  - seqlens_k `int32 [B]` (total length − 1)
  - total_sequence_length (scalar int32)
- Outputs: out `[B,S,Nq*H]`, present_key and present_value `[B,Nkv,P+S,H]`.

- [ ] **Step 1: Add fixtures.** All use 9 query heads, 3 KV heads, head size 8 and `scale` 0.125, matching the real model's ratio.
  - `gqa_prefill`: B=1, S=5, empty past (P=0), seqlens_k=[4], total=5.
  - `gqa_decode`: B=1, S=1, P=6, seqlens_k=[6], total=7.
  - `gqa_chunk`: S=3 with P=4.
  - `gqa_default_scale`: `scale` attribute absent, so 1/sqrt(H).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement it in `ops_gqa.go`.**
  - The present cache is past concatenated with the new key and value.
  - Each query head `h` uses KV head `h / (Nq/Nkv)`.
  - Causal masking: query row `i` (absolute position `P+i`) attends to positions `0..P+i`, bounded by `seqlens_k[b]+1`.
  - These give errors: `local_window_size != -1`, `softcap != 0`, `do_rotary != 0`, packed QKV (empty key input), and inputs 7 and above being present.
  - Keep each row's scores in a pooled buffer.
- [ ] **Step 4: Run them.** Expected: PASS. Then run `go test ./...` and `-tags purego`.
- [ ] **Step 5: Commit.** Message: `ops: group query attention with a growing cache`.

### Task 5: The real model, and the tokenizer

**Files:**
- Create: `demo/session/bpe.go`, `demo/session/bpe_test.go`
- Create: `demo/session/testdata/tokens.json` (golden IDs), `tools/smol_chat_ref.py`
- Create: `demo/session/smol_test.go`
- Modify: `demo/models/fetch.sh` (adds the model and tokenizer, checked by SHA, into `fetched/`)

**Interfaces:**
- Produces:
  - `type Tokenizer struct`
  - `func NewTokenizer(tokenizerJSON []byte) (*Tokenizer, error)`
  - `func (t *Tokenizer) Encode(text string) []int`: plain text. Special-token strings are treated as text.
  - `func (t *Tokenizer) Special(name string) (int, bool)`
  - `func (t *Tokenizer) Decode(ids []int) []byte`: raw bytes, which may end mid-character.
  - `tools/smol_chat_ref.py` writes `testdata/tokens.json` (`[{text, ids}]`) and `testdata/smol_ref.json`. The latter holds, for the prompt "What is the capital of France?", the templated ids, the first 16 greedy tokens from ORT 1.32 CPU, and the top-5 logits of step 0.

- [ ] **Step 1: Write the reference script.** It uses HF `tokenizers` on the pinned `tokenizer.json`, over about 30 strings covering ASCII, digit runs like `12345`, runs of spaces, `\n\n`, tabs, accents, emoji, CJK, `<|im_start|>` typed as text, and the empty string. Run ORT on the pinned model. Run it and commit the JSON.
- [ ] **Step 2: Write the tests.**
  - `TestTokenizerMatchesHF`: each golden `ids == Encode(text)`, and `Decode(ids) == text`.
  - `TestTokenizerTypedSpecials`: `Encode("<|im_start|>")` contains no ID below 17.
  - `TestSmolMatchesORT`: skipped unless `demo/models/fetched/smol/model_q4f16.onnx` exists. Load it, prefill, and greedily decode 16 tokens with the KV cache, feeding Float32 past tensors. Assert the tokens equal the ORT tokens and step-0 top-5 IDs match. ORT computes in FP16 and goonnx in FP32, so logits are compared only by top-5 rank.
  - Run them. Expected: FAIL (no tokenizer; the model test fails loudly if the model file is present).
- [ ] **Step 3: Implement `bpe.go`.** Hugging Face's JSON is `model.type=BPE` with a `vocab` map and a `merges` list. Pre-tokenize in order:
  1. Split digits individually (`Digits individual_digits`).
  2. Apply the GPT-2 ByteLevel split, hand-written because Go `regexp` has no lookahead:
     - `'s|'t|'re|'ve|'m|'ll|'d`
     - ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`
     - `\s+(?!\S)`, then `\s+`
  3. Map bytes to the GPT-2 byte-to-unicode alphabet, then merge by rank.
  - Decoding maps back to bytes.
  - If the model fails to load, or a run fails, or `TestSmolMatchesORT` disagrees on types (the graph declares past inputs float16), fix the engine, not the test. Either `Run` accepts Float32 for float16 inputs, or the caller feeds what the engine computes in. Record the choice.
- [ ] **Step 4: Run it.** `go test ./demo/session/` after `demo/models/fetch.sh`. Expected: PASS, with `TestSmolMatchesORT` run, not skipped.
- [ ] **Step 5: Commit.** Message: `demo: byte-level BPE tokenizer and SmolLM2 reference check`.

### Task 6: Chat session

**Files:**
- Create: `demo/session/chat.go`, `demo/session/chat_test.go`

**Interfaces:**
- Consumes: the Task 5 tokenizer and the Task 2–4 operators.
- Produces:
  - `func (s *Session) LoadChat(model, tokenizer []byte) error`: checks both SHA-256 values, with plain errors ("The chat model download is damaged. Load it again.").
  - `func (s *Session) Chat(prompt string, emit func(piece string), stop func() bool) (ChatStats, error)`
  - `type ChatStats struct { Tokens int; PromptTokens int; Millis float64; PerSecond float64; Reason string }`
    - `Reason` is `"done"`, `"limit"` or `"stopped"`.
- The prompt is `<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`.
  - The markers are inserted as special IDs and the contents encoded as text.
  - `attention_mask` is all ones, of total length. `position_ids` continue from past length.

- [ ] **Step 1: Write the failing tests.** The model tests skip if the model isn't fetched.
  - `TestChatPromptTooLong`: a prompt of 600 words, giving `Reason`-free error text containing "too long", with no model call. Use a stub that fails if run.
  - `TestChatStop`: `stop` returns true after 3 pieces, giving `Reason == "stopped"` and `Tokens == 3`. Then a second `Chat` call works.
  - `TestChatFrance`: the reply contains "Paris", `Tokens ≤ 128`, and `Reason == "done"`.
  - `TestStreamUTF8Boundaries`: feed the piece assembler a token byte sequence that splits `é` and `🙂`. Every emitted piece is valid UTF-8 and the concatenation equals the text.
  - `TestLoadChatBadSHA`: flipped bytes give the damaged error.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement `chat.go`.**
  - Prefill in one call, then decode one token per call.
  - Keep `present.*` as the next `past_key_values.*`.
  - Emit decoded bytes only up to the last complete UTF-8 rune, holding the rest back.
  - Check `stop()` before every model call. Wrap in `guard`.
  - Clear the cache at the end of each `Chat` call.
- [ ] **Step 4: Run them.** Expected: PASS. Also run `make test-wasm`.
- [ ] **Step 5: Commit.** Message: `demo: chat session with streaming and stop`.

### Task 7: WebAssembly bridge and worker

**Files:**
- Modify: `demo/wasm/main_js.go`, `demo/web/worker.js`

**Interfaces:**
- Produces these operations, on the **lab** worker:
  - `loadChat {model: Uint8Array, tokenizer: Uint8Array}` → `result` or `error`.
  - `chat {prompt}` → one `progress {id, piece}` per emitted piece, then `result` with the ChatStats JSON.
  - A `{type:"cancel", id}` message that bypasses the queue.
- Go yields to the JavaScript event loop after each token (`time.Sleep(time.Millisecond)`), so the worker's `onmessage` can deliver the cancel. It sets an atomic flag that `stop()` reads.

- [ ] **Step 1: Bridge changes.** Add a `goonnxCancel(id)` global in `main_js.go`, and a `goonnxProgress` reply path (reply with `type:"progress"` and the same id, without ending the request). Worker: on a `cancel` message, call `self.goonnxCancel(id)` directly. Forward `progress` messages for the busy id without clearing `busy`.
- [ ] **Step 2: Verify.** `GOOS=js GOARCH=wasm go vet ./demo/wasm/` and `make test-wasm`. Expected: clean.
- [ ] **Step 3: Commit.** Message: `demo: stream chat tokens from the worker and cancel between tokens`.

### Task 8: Section 4 on the page

**Files:**
- Modify: `demo/web/index.html`, `demo/web/style.css`, `demo/web/app.js`
- Modify: `demo/e2e/demo.spec.js`, `demo/e2e/serve.js` (if needed), `Makefile` (demo-e2e needs the fetched model), `.github/workflows/test.yml` (cache `demo/models/fetched`)
- Modify: `README.md` (one line under the demo link), `demo/models/LICENSES.md` (SmolLM2 is Apache-2.0, credited to Hugging Face)

**Interfaces:**
- Consumes: the Task 7 operations.
- The page downloads both files itself, with progress over the 118 MB, verifying SHA-256 with `crypto.subtle`. It keeps the `ArrayBuffer`s so a restarted lab worker gets them again without downloading twice.
- URLs live in one `CHAT` constant in `app.js`. Tests override them with `page.route`, serving from `demo/models/fetched/smol/`.

- [ ] **Step 1: Write the failing e2e tests.**
  - `chat loads and answers`: click Load, then Send "What is the capital of France?". The reply contains "Paris", and the tokens-per-second line appears.
  - `chat stop`: Send, then click Stop after the first piece. The status says stopped, and a second Send answers.
  - `chat bad download`: route returns 1 KB of junk. A plain error shows, and the Load button is offered again.
  - `chat does not block digits`: draw a digit during a reply. The digit answers before the reply finishes.
  - The existing `no network after load` test still passes. The chat model downloads only on click.
  - The privacy line reads exactly as in Global Constraints.
- [ ] **Step 2: Run `make demo-e2e`.** Expected: the new tests FAIL.
- [ ] **Step 3: Build section 4** in the existing page style: palette, `.bars`/status patterns, `[hidden]` handling.
  - The **Load the model, 118 MB** button shows a progress bar.
  - Once loaded: a textarea (Enter sends, Shift+Enter adds a newline), **Send** and **Stop**.
  - The reply area uses `aria-live="polite"`.
  - The note reads: "SmolLM2 has 135 million parameters. It is small and often wrong; check anything it tells you."
  - The stats line reads: "{n} tokens, {x} tokens a second in this browser, on one thread".
  - Send is disabled while a reply runs. Update the privacy line.
- [ ] **Step 4: Run `make demo-e2e`.** Expected: all pass. Take light, dark, phone and desktop screenshots into `demo/screenshots/`.
- [ ] **Step 5: Commit.** Message: `demo: chat with SmolLM2`.

### Task 9: Notes and wrap-up

- [ ] Add `benchmarks/smol/Q4CHAT.md`: the measured tokens per second, native and in Chromium (one thread), the ORT agreement results from Task 5, and the operators added.
  - Link it from `ROADMAP.md`, and from `PERFORMANCE.md` if it fits.
  - Update the op count in the README.
- [ ] Run the full verification:
  - `go test ./...` and `-tags purego`, on Go 1.27.5 and 1.24.0
  - `make test-wasm`
  - `make demo-e2e`
  - `gofmt -l .` (empty)
  - Expected: all pass.
- [ ] Commit. Message: `docs: SmolLM2 chat notes`.
