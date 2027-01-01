# Speech to Text Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** goonnx runs the Earshot 4-bit Cohere Transcribe 2 Nano unchanged, and the demo gets section 5, "Turn speech into text".

**Architecture:**
- **Engine, three changes:**
  - a many-row 4-bit matmul that unpacks to FP32 and uses the SIMD GEMM;
  - rotary embedding inside `GroupQueryAttention`;
  - `com.microsoft::MultiHeadAttention`.
- **`demo/session`:** log-mel features, token-to-text decoding, and the encoder–decoder loop, in pure Go, tested natively and in WebAssembly.
- **Page:** a new worker and section 5, like chat.

**Tech Stack:**
- Go 1.24+ (toolchain 1.27.5), `GOOS=js GOARCH=wasm`, plain JS/CSS/HTML, Web Audio, Playwright 1.63.
- Reference tools, for fixtures only, in `$S/venv`:
  - `onnxruntime` 1.32
  - `transformers` 5.27.1 (`CohereAsrFeatureExtractor`)
  - CPU `torch`

**Spec:** `docs/superpowers/specs/2027-01-01-transcribe-design.md`

## Global Constraints

- No new Go module. `go 1.24.0` stays. Tests pass on Go 1.24.0 and 1.27.5, with `-tags purego`, and in `make test-wasm`.
- **Files:** pinned `https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/<rev>/…`:
  - `encoder.onnx`: 863,923 B, SHA-256 `54c4b273…62`
  - `encoder.onnx.data`: 237,529,088 B, `e16816f2…63ff`
  - `decoder.onnx`: 36,711 B, `f08f34ae…748e`
  - `decoder.onnx.data`: 54,906,880 B, `2de24f54…405e`
  - Full hashes are in `manifest.json`. `<rev>` is read from the Hugging Face API at fetch-script time and pinned.
  - Tokenizer: `CohereLabs/cohere-transcribe-2.0-nano` `tokenizer.json`, at a pinned revision and SHA-256.
- **Features:** 16 kHz mono.
  1. Pre-emphasis 0.97: `y[0]=x[0]`, `y[t]=x[t]−0.97·x[t−1]`.
  2. STFT with `n_fft` 512, hop 160, a symmetric 400-sample Hann window zero-padded to 512 and centred, and `center=True` constant (zero) padding of 256 each side. Frames = 1 + len/160.
  3. Power spectrum, times a 128-band Slaney mel bank (Slaney norm, 0–8000 Hz).
  4. `log(x + 2⁻²⁴)`.
  5. Keep the first `len/160` frames. Normalise each band by its mean and its sample standard deviation (n−1) over those frames: `(x−mean)/(std+1e-5)`. Zero the rest.
  - Dither is off in goonnx, and off in the reference.
- **Prompt IDs:** the tokens `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`, `<|{mode}|>`, `<|{language}|>`, looked up in `tokenizer.json`.
  - Modes: `verbatim`, `clean`.
  - Languages: ar de el en es fr it ja ko nl pl pt vi zh, or `unklang` for auto.
- **Decoding:** greedy until token 3, capped at 448 tokens. Special tokens are skipped. `▁` becomes a space and the leading space is trimmed. `<0xNN>` pieces become bytes.
- **Clip cap:** 30 s (480,000 samples). Longer audio uses the first 30 s, with a notice.
- **Section title:** "Turn speech into text". Buttons:
  - **Load the model, 293 MB**
  - **Record**
  - **Choose an audio file**
  - **Transcribe**
  - **Stop**
- **Privacy line, verbatim:** "Everything runs in this tab on one thread. The chat and speech models are downloaded from Hugging Face; your drawings, images, recordings, models and messages are never uploaded."
- The microphone is requested only when the visitor presses **Record**.

## Review Focus

1. **Silence or very short clips** (under 0.2 s, or all zeros). Expect a plain message, or an empty transcript, with no NaN and no crash. The standard deviation of silent frames is 0, and the 1e-5 epsilon must hold. Test: `TestFeaturesSilence` (Task 4), `TestTranscribeSilence` (Task 5).
2. **Audio over 30 s, stereo, or at 44.1/48 kHz.** Expect mono at 16 kHz, truncated to 30 s, with a notice. Test: the `transcribe long stereo file` e2e test (Task 7).
3. **Microphone permission denied, or no microphone.** Expect a plain message, with the file option still working. Test: the `transcribe mic denied` e2e test (Task 7).
4. **Stop during the encoder** (one long call). Stop is heard only after it. The worker must not hang, and the next Transcribe works. Test: `TestTranscribeStop` (Task 5).
5. **The decoder repeating itself up to the cap.** Expect the reply to end at 448 tokens with "stopped at the length limit". Test: the limit path in `TestTranscribeLimit` (Task 5), with the cap lowered through an unexported variable.

---

### Task 1: Many-row 4-bit matmul through the SIMD GEMM

**Files:** Modify `lowbit.go`, `lowbit_test.go`.

**Interfaces:** Produces `nbitsGEMM(y, x []float32, weights []byte, scales []float32, zp, bias *Tensor, k, cols, block, blocks, zbytes int)`. `runNBits` uses it on the packed-byte path when `rows >= 8`.

- [ ] **Step 1: test.** Add `TestNBitsManyRows` in `lowbit_test.go`: rows ∈ {8, 33}, k ∈ {64, 100}, N=40, block 32, with and without uint8 zero points and bias. Compare against the portable per-element formula within `1e-4·(1+|want|)`.
- [ ] **Step 2: run.** `go test -run TestNBitsManyRows .` Expected: it passes on the old path. It's a guard, not RED, so also add a check that the rows ≥ 8 path was taken: a package-level counter `nbitsGEMMCalls` incremented in `nbitsGEMM`. The test asserts it grew. Expected: FAIL.
- [ ] **Step 3: implement.** Unpack the whole `[cols×k]` weight into a pooled FP32 buffer in `[k×cols]` layout: `(nibble − zp)·scale`. Then call `gemm(rows, cols, k, x, w, y, false, true)`, then add the bias.
- [ ] **Step 4: verify.** `go test ./...` and `-tags purego` pass. `TestSmolMatchesORT` still passes.
  - Re-profile the encoder on 10 s of audio, one thread. Expected: at least 10× faster than 29.9 s. Record the number in the ledger.
- [ ] **Step 5: commit.** `lowbit: many-row 4-bit matmul through the SIMD GEMM`.

### Task 2: Rotary embedding inside `GroupQueryAttention`

**Files:** Modify `ops_groupquery.go`, `tools/contrib_fixtures.py`, `testdata/contrib/`.

**Interfaces:**
- `do_rotary=1` with inputs 7 (`cos_cache [max, H/2]`) and 8 (`sin_cache`) rotates q and k before attention.
- Positions are `past+i`. Rotation is non-interleaved unless `rotary_interleaved=1`.
- Reuse the rotation code from `ops_rotary.go` as a shared helper `rotateHalf(v []float32, cos, sin []float32, interleaved bool)`.

- [ ] **Step 1: fixtures.** Add `gqa_rotary_prefill` (S=6, P=0) and `gqa_rotary_decode` (S=1, P=5). Both use 8 q heads, 4 KV heads, H=16, with a cos/sin cache `[32, 8]` and `scale` 0.088. Outputs come from ORT.
- [ ] **Step 2: run `TestContrib`.** Expected: the new cases FAIL with "do_rotary not supported".
- [ ] **Step 3: implement.** Rotate in place the copies of q (per q head) and of the new k (before it is appended to present_k).
- [ ] **Step 4: run.** Expected: PASS. All earlier GQA and rope fixtures still pass.
- [ ] **Step 5: commit.** `ops: rotary embedding inside group query attention`.

### Task 3: `com.microsoft::MultiHeadAttention`

**Files:** Create `ops_mha.go`. Modify `tools/contrib_fixtures.py`, `testdata/contrib/`.

**Interfaces:**
- Inputs: query `[B,S,N·H]`, and key and value either `[B,N,L,H]` (BNSH, as the decoder feeds) or `[B,L,N·H]`.
- Output: `[B,S,N·H]`. Attributes `num_heads` and `scale` (default 1/√H).
- Attention is non-causal.
- Errors for: a bias input, masks, past inputs, or extra outputs.

- [ ] **Step 1: fixtures.** `mha_cross_bnsh` (S=3, L=7, N=8, H=16, 4-D key/value) and `mha_cross_3d` (3-D key/value), from ORT.
- [ ] **Step 2: run.** Expected: FAIL.
- [ ] **Step 3: implement** in `ops_mha.go`.
- [ ] **Step 4: run.** Expected: PASS. Then `goonnx info` on `decoder.onnx` prints `compatible: yes`.
- [ ] **Step 5: commit.** `ops: multi-head cross attention`.

### Task 4: Log-mel features

**Files:**
- Create `demo/session/mel.go` and `demo/session/mel_test.go`.
- Create `tools/transcribe_ref.py`, which writes `demo/session/testdata/speech.wav` (16 kHz mono int16) and `speech_features.npy`.

**Interfaces:**
- `func LogMel(pcm []float32) (*onnx.Tensor, error)` returns `[1, frames, 128]` under the Global Constraints rules.
- `func decodeWAV(b []byte) ([]float32, error)` reads 16-bit PCM mono, for tests and the e2e fixture.

- [ ] **Step 1: reference.** Install CPU torch and transformers 5.27.1 into the venv from PyPI. Take a short public speech clip:
  - Source: the LibriSpeech dummy set `hf-internal-testing/librispeech_asr_dummy`, CC BY 4.0. Credit it in the testdata README.
  - Fall back to any CC BY or public-domain clip of 5–10 s.
  - Save it as `speech.wav`, and its features from `CohereAsrFeatureExtractor(dither=0)` as `speech_features.npy`.
- [ ] **Step 2: tests.**
  - `TestFeaturesMatchHF`: same shape, with a max absolute difference ≤ 2e-3 after normalisation.
  - `TestFeaturesSilence`: 1 s of zeros gives finite values.
  - `TestFeaturesShort`: 100 samples gives an error "too short" (fewer than 2 frames).
  - Run them. Expected: FAIL.
- [ ] **Step 3: implement.** A radix-2 512-point real FFT in Go, computed in float64. Build the Slaney mel bank at init, replicating `transformers.audio_utils.mel_filter_bank(norm="slaney", mel_scale="slaney")`.
- [ ] **Step 4: run.** Expected: PASS, natively and under `make test-wasm`.
- [ ] **Step 5: commit.** `demo: log-mel features for speech`.

### Task 5: Transcribe session

**Files:**
- Create `demo/session/transcribe.go` and `demo/session/transcribe_test.go`.
- Extend `tools/transcribe_ref.py` to write `testdata/transcribe_ref.json`: prompt ids and ORT greedy tokens and text, from HF features.
- Extend `demo/models/fetch.sh` with the 5 files under `fetched/transcribe/`, SHA-checked.

**Interfaces:**
- `func (s *Session) LoadTranscribe(encoder, encoderData, decoder, decoderData, tokenizer []byte) error`. Checks SHAs, loads both models, and resolves the external `.data` in memory. Use the existing external-initializer range support; add an in-memory loader if one is missing.
- `func (s *Session) Transcribe(pcm []float32, language, mode string, emit func(string), stop func() bool) (TranscribeStats, error)`
- `type TranscribeStats struct { Tokens int; AudioSeconds, EncoderMillis, Millis float64; Language, Reason string }`
  - `Language` is the detected language token when auto.
- `var transcribeMaxTokens = 448`.

- [ ] **Step 1: tests.**
  - `TestTranscribeMatchesORT`: speech.wav, `en`, verbatim. Tokens equal ORT's, and the text equals ORT's text.
  - `TestTranscribeAutoLanguage`: `unklang` gives the same text, and `Language == "en"`.
  - `TestTranscribeSilence`: 2 s of zeros gives no error, and the text is empty or whitespace.
  - `TestTranscribeStop`: stop after 2 pieces gives `Reason "stopped"`. A second call works.
  - `TestTranscribeLimit`: with `transcribeMaxTokens=3`, `Reason "limit"`.
  - `TestTranscribeBadSHA`.
  - All skip if the files aren't fetched.
  - Run them. Expected: FAIL.
- [ ] **Step 2: implement.**
  - Encoder: run once, keeping `cross_k` and `cross_v`.
  - Decoder loop, feeding each call: `input_ids`, `past_k/v_0..3`, `cross_k/v`, `seqlens_k = [total−1]` and `total_seq_len`.
  - Prefill the prompt in one call. Greedy after that. Stream through the `utf8Stream` chat already uses.
- [ ] **Step 3: run.** Expected: PASS. Record native and WebAssembly times for the clip in the ledger.
- [ ] **Step 4: commit.** `demo: speech to text session`.

### Task 6: Worker and bridge

**Files:** Modify `demo/wasm/main_js.go` and `demo/web/worker.js`.

**Interfaces:**
- `loadTranscribe {urls…}`: the worker fetches the 5 files, with progress as `what: "speech model"` (encoder data) and `"speech files"`.
- `transcribe {pcm: Float32Array, language, mode}` streams `piece` messages, then the stats as the result. The existing `cancel` message works.

- [ ] **Step 1: implement.** Pass the PCM as bytes with `js.CopyBytesToGo` on a Uint8Array view.
- [ ] **Step 2: verify.** `GOOS=js GOARCH=wasm go vet ./demo/wasm/` and `node --check demo/web/worker.js`.
- [ ] **Step 3: commit.** `demo: speech requests in the worker`.

### Task 7: Section 5 on the page

**Files:**
- Modify `demo/web/index.html`, `style.css` and `app.js`.
- Modify `demo/e2e/demo.spec.js`, `serve.js` (a `/transcribe/` route like `/smol/`) and `playwright.config.js` (Chromium fake media flags in a second project, or `launchOptions`).
- Also: `demo/models/LICENSES.md`, `README.md`, `.github/workflows/test.yml` (cache key).

**Interfaces:**
- Consumes the Task 6 operations.
- Audio to 16 kHz mono: `decodeAudioData`, then `OfflineAudioContext(1, n, 16000)`, truncated to 30 s.
- Recording: `getUserMedia` on Record, captured through an `AudioContext` and an `AudioWorklet` or `ScriptProcessor` into Float32 chunks. Resample at the end. Show a timer and a level meter. Stop recording at 30 s.

- [ ] **Step 1: e2e tests.**
  - **`transcribe a file`:** route the HF URLs to `/transcribe/`, load, choose `speech.wav`, Transcribe. The text contains a word from the ORT reference, and the stats show seconds.
  - **`transcribe recording`:** a project using `--use-fake-ui-for-media-stream --use-fake-device-for-media-stream --use-file-for-fake-audio-capture=<speech.wav>`, with microphone permission granted. Record about 3 s, stop, Transcribe. A non-empty transcript appears.
  - **`transcribe mic denied`:** no permission. Record shows the message "The microphone isn't available. Allow it in the browser, or choose an audio file instead."
  - **`transcribe long stereo file`:** a 35 s stereo 44.1 kHz WAV generated by `make_fixtures.py`. The notice "Only the first 30 seconds are transcribed." appears.
  - **`transcribe stop`.**
  - **Privacy line text.**
  - Run them. Expected: FAIL.
- [ ] **Step 2: build.**
  - Section 5 in the page style, with its own worker.
  - Language `<select>`: "Detect automatically" plus the 14 languages by name. Clean/verbatim as two radio buttons.
  - Note: "Cohere Transcribe 2 Nano has 450 million parameters. Check important transcripts."
  - Stats: "{seconds} s of audio in {t} s in this browser, on one thread".
- [ ] **Step 3: run.** `make demo-e2e` runs all tests, old and new. Take light, dark and phone screenshots.
- [ ] **Step 4: commit.** `demo: speech to text`.

### Task 8: Notes and wrap-up

- [ ] Write `benchmarks/TRANSCRIBE.md`:
  - encoder speed before and after Task 1;
  - WebAssembly timings;
  - the ORT agreement;
  - the feature check;
  - the operators added.

  Link it from `ROADMAP.md` and `PERFORMANCE.md`.
- [ ] Full verification: Go 1.27.5 and 1.24.0, purego, `make test-wasm`, `make demo-e2e`, gofmt. Commit: `docs: speech to text notes`.
