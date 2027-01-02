# Packed INT4 decoding on AVX2

The [entry study](../README.md) identified packed dot products as a target for arithmetic optimization. This change keeps the existing 4-bit format, FP32 accumulation and zero-point correction. It does not depend on a memory-bandwidth assumption.

| Decoder | Steps per process | Previous median | AVX2 median | Paired speedup |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M Instruct | 15 | 105.09 ms | 47.00 ms | 2.15× |
| Cohere Transcribe 2 Nano | 24 | 66.22 ms | 30.05 ms | 2.14× |

[Per-step timings and output fingerprints](paired.jsonl) cover four alternating pairs per model. The two time columns are medians of process medians. Speedup is the geometric mean of within-pair median ratios. All eight pairs improved, ranging from 1.90× to 2.58×. The baseline is 5582236, with the same test copied into both builds. Linux amd64, Go 1.26.1, one logical CPU on a shared AMD EPYC 9V74, one worker, default build tags.

Each process runs both models, with chat first. The replay times Model.Run on successive single tokens from the stored reference sequence. It excludes loading, speech encoding, prompt processing, input construction, hashing and output checks. The first prediction comes from the prompt. All 16 chat and 25 speech choices matched their ONNX Runtime references in each process. Per-model SHA-256 digests matched across all processes. They cover FP32 logits from prefill and each decode step followed by the final present tensors in sorted output-name order, serialized as little-endian FP32 bits. These fixtures are regression checks, with one prompt and one clip. They cannot establish general task quality, browser speed or long-context performance.

## Implementation

For packed blocks of 32 or 64 elements, the amd64 AVX2 helper interleaves low and high nibbles, masks them to four bits and widens eight values at a time to FP32. Multiplication and addition remain separate. Adding each vector's lower then upper half into the four original accumulators preserves the scalar reduction order. Other lengths, CPUs without AVX2, pure Go and WebAssembly use the scalar implementation. The separate large-batch GEMM path is unchanged.

## Reproduction

From the repository root on Linux amd64 with AVX2 and Go installed, use the [pinned demo exports](../../../demo/models/fetch.sh). The study used the same checksums with GOONNX_SPEECH_DIR set to a temporary directory. Choose an available CPU.

```sh
sh demo/models/fetch.sh
go test -run 'TestNibbleDotOrder|TestLowBit|TestSmolPackedINT4' .
CPU=0 sh benchmarks/phase10/avx2/replay.sh > /tmp/paired.jsonl
```
