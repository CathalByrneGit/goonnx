# Speech to text with Cohere Transcribe 2 Nano

The browser demo's speech section runs [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) in the [4-bit ONNX conversion](https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4) made for Earshot, unchanged.
- Revision: `9cc0018099d977756fb517f2f03c118a7661b661`
- Files: `encoder.onnx` + `.data`, 238 MB; `decoder.onnx` + `.data`, 55 MB
- Tokenizer: Cohere's own `tokenizer.json`, at revision `d99838e2…`

The model has 450 million parameters and covers 14 languages. Its weights are 4-bit `MatMulNBits`, asymmetric, with blocks of 32 in the encoder and 64 in the decoder; activations are FP32.

## Credit

This work follows Robert Wittams's [Earshot](https://robert.wittams.com/posts/earshot/), which showed Cohere Transcribe 2 Nano running in a browser tab with WebGPU and published the [4-bit ONNX conversion](https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4) used here, with its export scripts and checksums. The model itself is [Cohere's](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), under Apache 2.0. The test clip is from LibriSpeech.

## What goonnx needed

| Change | Check |
| --- | --- |
| Many-row 4-bit matmul through the SIMD GEMM (`nbitsGEMM`) | `TestNBitsManyRows`: 8 and 33 rows, K of 64, 100 and 300, with and without zero points |
| Rotary embedding inside `com.microsoft::GroupQueryAttention` (`do_rotary`) | ONNX Runtime 1.32 fixtures: 6-token prefill, 1-token decode after 5 |
| `com.microsoft::MultiHeadAttention`, cross attention without bias, masks or cache | ONNX Runtime fixtures: key and value as `[B,N,L,H]` and as `[B,L,N·H]` |
| External data from memory (`Options.ExternalData`), as the browser has no files | `TestExternalInMemory`; external packed 4-bit weights are read as bytes, not widened to integers |

Operators now total 110. Fixtures use the same tolerance as the chat operators: 1e-5 + 1e-4 × |reference|.

## Encoder speed

One thread, 10 s of random features (1000 frames), this container's x86-64 CPU:

| Matmul path | Time |
| --- | --- |
| One row at a time (the chat kernel) | 29.9 s |
| Unpack each whole weight to FP32, then the SIMD GEMM | 3.9 s |
| Same, decoding through a 16-entry table | 3.2 s |
| Unpack and multiply 256 rows of K at a time, so the unpacked panel stays in cache | 2.75 s |

The GEMM path is used from 8 rows up. Fewer rows keep the one-row kernel, which chat's decoding uses.

## Agreement with ONNX Runtime

Clip: LibriSpeech dev-clean 1272-128104-0000, 5.9 s, CC BY 4.0 (`demo/session/testdata/speech.wav`).

- **Features.** Go's log-mel features match Hugging Face's `CohereAsrFeatureExtractor` (dither off) within 2e-3 (`TestFeaturesMatchHF`). Go computes them in float64.
- **Transcript.** goonnx chose the same 25 greedy tokens as ONNX Runtime 1.32, English, verbatim (`TestTranscribeMatchesORT`). Both give: "Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel." Automatic language detection gives the same text.
- **Encoder on silence.** On the same input features, goonnx's `cross_k` is within 1.4e-4 of ONNX Runtime's.

## Silence

On exact digital silence the model invents text. ONNX Runtime and goonnx both answer "So, what do you think?" when given all-zero features. Hugging Face's extractor hides this: working in float32, it turns silence into rounding noise of up to 0.28, and the model then says nothing. Go's float64 features are exactly zero. So the demo does not run the model on near-silent audio, peak below -60 dBFS, and says "No speech was heard" instead.

## Speed

The 5.9 s clip, one thread:

| Where | Total | Encoder |
| --- | --- | --- |
| Native, x86-64 | 4.5 s | 3.0 s |
| WebAssembly in Node | 14.4 s | 10.7 s |
| Headless Chromium, the demo page | 17.5 s | |

In the browser a transcript takes about three times as long as the audio, so a 30-second recording takes about 1.1 minutes. The encoder is most of it. Earshot's own page uses WebGPU and takes well under a second.

## Not done

- Word timestamps (`align.onnx`).
- Clips over 30 s, which Cohere's processor splits at quiet points.
- Live transcription while speaking.
