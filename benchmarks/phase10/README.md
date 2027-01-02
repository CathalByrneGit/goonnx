# Phase 10 entry assessment

The [WebAssembly SIMD and ARM64 NEON follow-up](portable/README.md) includes paired decoder measurements under Node and ARM64 correctness checks under emulation.

The [AVX2 follow-up](avx2/README.md) accelerated the existing packed arithmetic on both decoders without changing precision.

**Defer the broader precision study.** The current single-token INT4 path dominates both decoder profiles. This probe found no consistent benefit from reusing weights sooner. It does not establish a bandwidth limit. Keep the existing precision and prioritize profiling the packed dot product, zero-point correction and scaling on dedicated hardware.

| Decoder | Packed calls | Packed weights | Median step | INT4 share | Grouped time change | Grouped wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 | 210 | 50.625 MiB | 90.61 ms | 91.24% | +7.23% | 3/6 |
| Cohere Transcribe 2 Nano | 37 | 36 MiB | 60.75 ms | 90.19% | +2.70% | 2/6 |

[Raw timings](locality.csv) · [Summary](summary.csv) · [Test](../../phase10_test.go)

## What was measured

One logical CPU of a shared AMD EPYC 9V74, Linux amd64, Go 1.26.1, 32 MiB reported L3 per cache domain. Both models use the pinned demo exports. Speech uses the repository's precomputed features and the actual encoder outputs. The first two greedy choices matched the stored ONNX Runtime references on the chat prompt and speech clip. Each profiled step replays the second choice from the same past. Encoder time, prompt processing and token selection are excluded.

The test captures the real activations for each packed MatMulNBits call in that step. It verifies exact projection replay before timing. Each pair repeats the same work four times in two orders, alternating which order runs first. Cyclic visits all layers once per pass. Grouped repeats each layer four times before moving on. This changes locality, including activation reuse. Grouping is a diagnostic only because a real autoregressive decoder depends on earlier outputs.

The table reports median per-step INT4 time fractions and geometric means of paired elapsed-time ratios. One noisy SmolLM2 pair reached 519 ms grouped versus 323 ms cyclic. No slowdown claim follows from six pairs. A separate sequential scan touched one byte per 64-byte block over the same weights four times. Median scan times were 2.81% and 4.48% of cyclic time respectively. This excludes scales, zero points and arithmetic. It is neither a DRAM counter nor a direct estimate of the memory component of inference. Confirm with hardware counters and controlled bandwidth changes before investing in smaller formats.

## Evaluation data

The [checked-in references](../../demo/session/testdata/README.md) cover one prompt and one utterance. They support regression checks only. Candidate datasets for a later quality study are:

- [LibriSpeech](https://www.openslr.org/12/) under CC BY 4.0. Use dev-clean for calibration and test-clean for held-out word error rate, excluding the existing demo clip from independent checks.
- [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc), listed as CC BY-SA 4.0. Use disjoint training and test questions for multiple-choice accuracy with a frozen prompt and scoring rule. This is a narrow reasoning task and cannot establish general chat quality.

No corpus evaluation was run. Before comparing formats, pin dataset revisions, record attribution and split manifests, and establish baseline scores and allowable accuracy loss.

## Reproduction

Run from the repository root with both models fetched and verified by the [demo script](../../demo/models/fetch.sh). The run here used the same five model file hashes with the speech files in a temporary directory. Choose an available CPU.

```sh
sh demo/models/fetch.sh
GOONNX_SPEECH_DIR=demo/models/fetched/transcribe GOMAXPROCS=1 taskset -c 0 go test -count=1 -run '^TestDecodeLocality$' -v . > /tmp/decoder.log
head -1 benchmarks/phase10/locality.csv > /tmp/decoder.csv
sed -n 's/^.*locality,//p' /tmp/decoder.log >> /tmp/decoder.csv
python3 tools/phase10.py /tmp/decoder.csv
```
