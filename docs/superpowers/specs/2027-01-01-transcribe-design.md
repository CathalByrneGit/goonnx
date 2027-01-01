# Speech to text with Cohere Transcribe 2 Nano in the browser demo

## Intent

The owner's focus is speech to text. Show goonnx turning recorded speech into text in a browser tab, beside the digit, text, own-model and chat sections. Nothing the visitor says leaves the tab.

## Goals

- **The engine runs the Earshot 4-bit conversion unchanged:**
  - Model: `rjwittams/cohere-transcribe-2-nano-onnx-q4`, i.e. `encoder.onnx` + `.data` and `decoder.onnx` + `.data`.
  - Licence: Apache-2.0; the weights are Cohere's.
  - SHA-256s are in the conversion's `manifest.json`.
  - The tokenizer is from `CohereLabs/cohere-transcribe-2.0-nano`.
- **A fast 4-bit matrix multiply for many rows.** The encoder sends about 125 rows (10 s of audio) through 4-bit weights. Each weight matrix is unpacked into a temporary FP32 buffer and multiplied with the existing SIMD GEMM.
  - Today: 30 s for 10 s of audio on one thread.
  - Target: at least 10× faster natively.
  - Chat's prompt reading benefits too.
- **`com.microsoft::MultiHeadAttention`** (cross-attention from the decoder to the audio), checked against ONNX Runtime.
- **Audio features in Go:** 16 kHz mono in, 128-band log-mel features out. The settings come from Cohere's `processor_config.json`:
  - `n_fft` 512, window 400, hop 160
  - pre-emphasis 0.97, dither 1e-5

  Check against Hugging Face's `CohereAsrFeatureExtractor`, with dither off.
- **Tokenizer and prompt:** the prompt is `▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|{mode}|> <|{language}|>`, where:
  - mode is `verbatim` or `clean`;
  - language is one of 14, or `unklang` for auto-detect.

  Decoding is greedy, to the end token (id 3), capped at 448 tokens. The text is detokenized.
- **Demo page, section 5: "Turn speech into text"**
  - **Load the model, 293 MB** with a progress bar. The files download from Hugging Face only when pressed.
  - **Record**: up to 30 s, with a timer and a level meter.
  - **Choose an audio file**: anything the browser can decode, converted to 16 kHz mono in the tab. Longer clips use the first 30 s, with a notice.
  - A language picker (default: detect automatically) and a clean/verbatim choice.
  - **Transcribe**. Text appears token by token, then the time taken beside the clip length.
  - **Stop**, as in chat.
  - Runs in its own worker.

## Non-goals

- Live transcription while speaking.
- Word timestamps (`align.onnx`).
- Clips over 30 s, or chunking with overlap.
- Speaker identification.
- WebGPU.
- Hosting the model ourselves.
- Our own conversion of the model.

## Anti-goals

- Audio or text leaving the tab.
- The page freezing.
- Presenting transcripts as reliable.
- Asking for the microphone before the visitor presses Record.

## Constraints

- No new Go module. `go 1.24.0` stays. Plain web files only.
- Browser memory: the encoder's 4-bit weights stay packed. The FP32 unpack buffer is per call and the size of the largest matrix (a few MB), not the whole model.
- Existing tests keep passing. The "no network after load" test excludes this model, which downloads only on request.
- Privacy line: *"Everything runs in this tab on one thread. The chat and speech models are downloaded from Hugging Face; your drawings, images, recordings, models and messages are never uploaded."*

## Approaches

| Approach | Trade-off | Decision |
| --- | --- | --- |
| Record, then transcribe the whole clip | Simple; the model sees the whole clip; fits browser speed | **Chosen** |
| Live, re-running on growing audio | Feels impressive, but much harder, and would lag at browser speed | Rejected by the owner |
| Earshot conversion vs converting it ourselves | Ours would mean running Cohere's or Earshot's Python, which we avoid | Use Earshot's |

## Left to the builder

- `MultiHeadAttention` semantics, from the ONNX Runtime contrib spec, restricted to what the decoder uses.
- The exact feature normalisation, matched numerically to Hugging Face's extractor.
- How the recording is captured and resampled (Web Audio).
- The section's layout within the page style.
