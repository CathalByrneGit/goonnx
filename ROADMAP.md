# A staged CPU inference roadmap

**Decision proposed today** — fund a short reliability and measurement cycle. Make the next investment conditional on repeatable end-to-end improvements. A portable Go runtime is useful even when a native engine wins on throughput. Measure whether startup, deployment size, memory use or predictable latency actually make up the difference for users.

The [competitive baseline](COMPETITIVE.md) covers six networks and nine individual operators. The [earlier measurements](PERFORMANCE.md) compare goonnx with its previous revision. Keep both baselines. They answer different questions.

This is a proposal for a small team, with elapsed time counted from approval. Time windows are indicative and may overlap after a gate passes. Targets are engineering decisions to revisit with evidence, not forecasts or promises. No phase authorizes a release, a hardware purchase or a change to the default precision.

## Current position

**Phase 8 screening is complete. Its performance target remains unmet.** The [first held-out tuning screen](benchmarks/phase8/README.md) found a consistent median gain only for ResNet. The [fixed-policy and concurrency study](benchmarks/phase8/policies/README.md) reproduced every ResNet choice with a shape rule. The [transfer and queued inference study](benchmarks/phase8/transfer/README.md) found mixed OCR results and no consistent tail benefit from limiting concurrent requests. Keep defaults unchanged. Defer Phase 9 compilation pending evidence for the 15% criterion or a documented startup constraint. The [Phase 10 decoder probe](benchmarks/phase10/README.md) found no consistent weight reuse benefit. Bandwidth limits remain unproven. The [AVX2 arithmetic follow-up](benchmarks/phase10/avx2/README.md) measured 2.15× and 2.14× single-token speedups on the two native decoder fixtures. [WebAssembly SIMD](benchmarks/phase10/portable/README.md) improved decoding under Node. ARM64 NEON passed emulated checks. Validate on browsers and physical ARM64 before making deployment claims. Broader precision research remains conditional. Keep Phase 7 open for dedicated x86 and physical ARM64 checks at one and four workers over two days. Defer fixed-stride cache work unless profiling identifies a deployment bottleneck.

The [SmolLM2 chat replay](benchmarks/phase7/smolchat/README.md) measured 2.17× faster single-token decoding from the packed INT4 change. This one-prompt CPU check supplements the six-network screen. The [growing-cache check](benchmarks/phase7/smolchat/README.md#growing-cache-allocations) reduced allocation traffic with spare capacity up to 511 past tokens. Longer latency runs and browser timings remain open.

Phases 1–5 have working implementations and regression coverage. Phase 6 has 18 passing network comparisons, with dedicated-host reproducibility, malformed inputs and hardware coverage still open. Phase 7 is in validation. The mixed-precision MiniLM result clears the 25% memory target on one fixture. The [single-host comparison](benchmarks/phase7/README.md) cleared the 15% warm median target for vision and speech in a preliminary run. Two performance requirements still need validation across hardware and days, including the 5% p95 limit in every family. The longer MiniLM check measured +8.4% p95. An [opt-in GELU fusion](benchmarks/phase7/gelu/README.md) measured −21.2% p95 against the same baseline on the regression input. The [balanced candidate screen](benchmarks/phase7/balanced/README.md) improved MiniLM median latency at 16–256 tokens. OCR p95 rose 7.6% despite neither OCR model using fused GELU. The [longer OCR replay](benchmarks/phase7/ocr/README.md) measured −11.9% p95 against the frozen baseline and +2.4% against the previous default in a separate run. The [5×5 depthwise AVX2 kernel](benchmarks/phase7/ocr/DEPTH5.md) reduced OCR median latency by 17.0% and p95 by 15.7% against the previous candidate on this shared host. The [40-call default screen](benchmarks/phase7/default5/README.md) measured −16.5% OCR p95 and +17.5% MiniLM p95 against the frozen baseline. On af09fca, opt-in GELU lowered MiniLM p95 by 25.1% against the matching default. The [balanced GELU run and ResNet follow-up](benchmarks/phase7/pool3/README.md) cleared both latency targets for the opt-in build on one host. Separately, the default 3×3 MaxPool change lowered ResNet median latency by 7.5% with uncertain p95. Repeat across hosts and worker counts. Phases 9–10 remain conditional.

## How to decide

- Use four equally weighted families. Vision includes MobileNetV2 and ResNet-18. OCR includes the detector and recognizer. Embeddings use MiniLM. Speech uses stateful Silero VAD. Keep the LSTM, attention, dense, convolution and integer cases as diagnostics. Expand speech and embedding coverage before making general claims.
- For each model record warm median and p95 latency, throughput, cold load plus first run, peak memory, allocations, output error and supported shapes. Use matched CPU affinity, precision and threads. Compute a latency ratio by dividing goonnx time by ORT time. Take the geometric mean within each family, then across families. Publish failures as failures. A missing model blocks a gate rather than improving the score.
- Freeze weights, input hashes, compiler, host, CPU policy and provider settings for each comparison. Test one and four workers on dedicated x86 and physical ARM64 hardware. Repeat across at least five independent, alternating process pairs and two days. Report uncertainty on paired ratios. For release gates, require the upper 95% confidence bound to meet each regression limit. Repeat inconclusive trials before deciding.
- Compare default, tuned and experimental variants separately. Include calibration cost and first-call latency. Measure break-even calls as extra setup time divided by time saved per call. If no calls are saved, keep the default.
- Begin with exact integer results and FP32 absolute tolerance 1e-5 plus relative tolerance 1e-4. Check every output, shape and non-finite value. Hold out real data for classification accuracy, OCR character error rate and detection F1, retrieval recall and speech false positives and misses. Agree on per-task acceptance margins before tuning. A tolerance change requires a documented cause and held-out task results.

## Phases 1–5 — Foundations and regression checks

The [original performance measurements](PERFORMANCE.md) remain the historical baseline. Reuse these foundations when testing new ideas.

| Phase | Existing work | Check for subsequent experiments |
| --- | --- | --- |
| 1 | SIMD, packed weights, direct convolution and tiled attention | Replay dynamic and prepacked matrix shapes separately. Keep scalar reference outputs. |
| 2 | Graph storage reuse, fusion and Winograd | Compare implicit panels with im2col and Winograd. Verify fused operations run once and track scratch space per worker. |
| 3 | Integer dot products and quantized operators | Use INT8 as the baseline for low-bit work. Check zero points, overflow and grouped convolutions. |
| 4 | INT4, lookup tables and BF16 | Measure table construction and retained weight bytes alongside warm throughput. |
| 5 | CPU and shape-specific tuning | Validate candidate outputs, rotate execution order and retest saved plans on held-out inputs. |

## Phase 6 — Establish trust (weeks 1–4)

Run `go test -cpu 1 -run '^$' -bench PanelGEMM -count 8` to replay selected M×N×K shapes traced at gemmEpi and dense with the six comparison inputs. Dynamic cases include runtime panel preparation. Prepacked cases prepare weights outside the timer. These diagnostics omit fused output processing. A fixed-size array copy experiment produced mixed results across six dynamic shapes in four paired trials. Production packing stays unchanged.

The [MobileNetV2 follow-up](benchmarks/MOBILE.md) adds AVX2 depthwise convolution and bias clipping. All 18 numerical comparisons passed again.

**Progress** — the [Silero follow-up](benchmarks/SILERO.md) covers branch weight preparation, short 1-D convolution and two stateful sample rates. All six networks passed [three numerical input checks each](benchmarks/phase6-accuracy.csv) against ORT. Reproduce using the comparison command with models `mobile resnet rec det minilm silero` and `--runs 2 --rounds 1 --seed 42`, repeating with seeds 43 and 44 and new output paths. Treat these runs as correctness checks only. The dedicated-host stability, malformed-input and hardware coverage gates remain open.

**Deliverable** — a reproducible compatibility and performance report plus prioritized issue list.

1. Reproduce the single-worker baseline on a dedicated host. Add native ORT timings to quantify Python overhead for small calls. Measure the executable size and cold process startup of minimal Go and native applications. Separate model loading, preprocessing, execution and postprocessing.
2. Run multiple image sizes, MiniLM lengths 16, 64, 128 and 256, and recurrent streams with carried state. Add a detector, a second embedding model, a second speech model and one complete INT8 network. Publish exact versions, licenses, unsupported operators and failures.
3. Add a fast PR job for Go tests, pure Go, race checks and generated numerical references. Run complete models on a separate scheduled runner. Fuzz model parsing, negative axes, tensor lengths, external data ranges and quantization parameters with memory limits. Audit SIMD bounds and buffer aliases. Make malformed models return errors.
4. Sample the Go CPU and heap profiles for each family. Split convolution by pointwise, depthwise and other shapes. Trace operators inside If branches. Quantify recurrent weight transforms, tensor conversions and branch allocations before selecting a rewrite.

**Proceed when** all six current networks pass at least three input cases each, no known crash or race remains in the tested paths, repeat medians are stable within 10% and the team can reproduce the baseline from a clean checkout. If the machine is noisy, move the benchmark first. If correctness fails, freeze optimization and reduce the failure to a fixture.

## Phase 7 — Reduce memory traffic (months 2–3)

[Causal attention](benchmarks/KV.md) now supports explicit FP32 past and present tensors. Opt-in caller-owned buffers passed concurrent-stream tests and reduced per-call allocations through 8,192 tokens. The [TinyStories decoder](benchmarks/DECODER.md) matched all 64 token choices through 256 input positions. Cached and uncached Go logits agreed exactly, but the strict ONNX Runtime logit comparison failed. [Matched-input replay](benchmarks/trace/README.md) passed for all 440 sampled outputs. Higher-precision attention increased the logit mismatch count. [Independent rounding experiments](benchmarks/rounding/README.md) increased the decoder violation count. Keep the existing arithmetic and gate. [DistilGPT2](benchmarks/distilgpt2/README.md) passed the same strict check on 16 choices. Both decoders now report probability distance alongside logit error. [Grouped-query attention](benchmarks/GQA.md) passed 32 comparisons against ONNX Runtime and explicitly repeated KV heads. [SmolLM2-135M](benchmarks/smol/README.md) matched all 16 token choices. The short prompt failed strict logit checks. Using the same SIMD kernel for trailing rows eliminated cached vs full-prefix differences. [Matched-input replay](benchmarks/smol/README.md#short-prompt-replay-after-the-trailing-row-fix) cleared the final projection in isolation. [Independent FP64 replay](benchmarks/smol/README.md#independent-fp64-decoder) found that both runtimes passed on 17 of the 25 disputed logits. ORT had lower mean absolute error on both prompts. [Split accumulation](benchmarks/smol/ACCUMULATION.md) reduced FP64 error while preserving cache parity, but slowed measured prefill projections. Keep the current default. [AVX2 register accumulation](benchmarks/smol/ACCUMULATION.md#avx2-register-accumulation) preserved exact cached vs full-prefix agreement. Single-row medians improved but prefill regressed, and controls were noisy. [Paired prefill tests](benchmarks/smol/ACCUMULATION.md#paired-prefill-measurements) of the unrolled split2 kernel showed mixed changes within 3.2% of default across five shapes. Repeat on a dedicated host before changing dispatch. Hugging Face's own [4-bit SmolLM2 export](benchmarks/smol/Q4CHAT.md) now runs unchanged, after four ONNX Runtime operators were added and checked. It chose the same 16 greedy tokens as ONNX Runtime, and it powers the browser demo's chat. [Cohere Transcribe 2 Nano](benchmarks/transcribe/README.md), in Earshot's 4-bit conversion, now runs unchanged after rotary GQA and `MultiHeadAttention` were added. It chose the same 25 tokens as ONNX Runtime on a LibriSpeech clip, and it powers the demo's speech section. A many-row 4-bit matmul made its encoder 10.9 times faster.

The [external weight loader](benchmarks/external/README.md) now reads only each initializer range. MobileNetV2 peak process memory fell 33% on the shared-file fixture. The [compact loader](benchmarks/compact/README.md) reduced incremental peak by 26.1% on a mixed-precision MiniLM export. The warm latency and p95 gates remain open.

**Reduce convolution scratch traffic.** [CPU convolution study](https://arxiv.org/abs/2509.26217). The [partial-panel experiment](benchmarks/PANELS.md) is available through tuning. Test horizontal stride two separately. Compare with im2col for ResNet and OCR. Measure scratch bytes and check row boundaries, padding and fused output offsets.

**Deliverable** — compact constant storage and a measured improvement on complete networks.

- Extend compact INT8, UINT8 and INT4 storage to eligible branch-local constants after auditing captures. Avoid retaining both int64-expanded and byte-packed constants where all readers allow it. Account for metadata, shared tensors and the existing weight cache. Keep public tensor conversions compatible.
- For Silero, retain the Phase 6 reusable weights inside If subgraphs and test branch-local lifetime planning against nested control flow and captured views. Reuse state safely across sequential frames and isolate concurrent streams.
- For vision and OCR, compare direct and packed pointwise kernels, vectorized depthwise rows and removal of redundant layout changes on the observed shapes. For MiniLM, profile the memory and compute cost of projection weights, intermediate tensors and the exported GELU sequence.

**Proceed when** a complete quantized model uses at least 25% less incremental peak memory, two families improve warm median by at least 15% over the frozen Go baseline and no family regresses over 5% in p95. If compact storage increases conversion cost, keep it only for immutable weights with specialized readers. Drop unsuccessful kernels independently.

## Phase 8 — Select kernels with evidence (months 3–6)

The [BF16 cache pilot](benchmarks/smol/README.md#bf16-retained-cache-pilot) halved retained payload but incurred conversion costs and substantial logit drift. Keep it test-only. Benchmark grouped-query attention and lower-precision cache storage separately. Validate incremental logits against full prefixes, including mixed prefill lengths and window boundaries.

**Measure cache reuse.** [Communication-avoiding GEMM](https://arxiv.org/abs/2601.16294). The [first blocked traversal experiment](benchmarks/cache/README.md) produced mixed results. Keep the existing heuristic. The [isolated schedules](benchmarks/cache/README.md#isolating-dynamic-and-prepacked-traversal) showed no repeatable OCR gain on the shared host. Require dedicated-host replication before adding shape rules or trying a space-filling curve. Large multicore BF16 results need separate validation for single-worker FP32.

**Keep fast multiplication experimental.** [FalconGEMM](https://arxiv.org/abs/2605.06057). Our selected shapes have at most 240 rows. Revisit one-level Strassen with fused packing when representative larger shapes arrive. Check cancellation error as well as added memory traffic.

**Deliverable** — robust tuning with a small, explainable search space.

- Add candidate block sizes, packing policies, serial thresholds and fusion choices only where profiles establish a bottleneck. Start with a bounded search. Compare it with the best fixed heuristic and an exhaustive offline search on representative shapes.
- Calibrate on several inputs and validate on held-out lengths, batches and machines. Invalidate plans on incompatible CPU features, runtime builds, model weights and worker budgets. Report why candidates were rejected.
- Measure concurrency with 1, 4 and 16 callers. Bound total intra-op work. Test scheduler changes against Go's default scheduler and measure tail latency and memory.

**Proceed when** tuning improves held-out median by at least 10% in two families over the best fixed policy, amortizes within 1,000 calls on the target service, and preserves Phase 7 regression limits. Only investigate learned search if it beats the bounded search at equal calibration cost. If heuristics tie, ship the simpler policy.

## Phase 9 — Decide whether to compile models (months 6–9)

If the compilation gate passes, plan per-layer cache lifetime and reuse from explicit graph dependencies. Require a branch-safe fallback when a prefix is shared.

If the entry condition holds, specialize only measured winners from Phase 8. Compare precomputed panel offsets and static scratch allocation with the same kernels under runtime tuning.

**Entry condition** — profiling shows dispatch, shape handling, allocations or repeated preparation account for at least 15% of target latency, or cold startup dominates a documented deployment. Otherwise skip compilation and continue kernel work.

**Deliverable** — an opt-in ahead-of-time prototype for a fixed-shape vision network and a bounded-length encoder. Reuse verified kernels, precompute tensor offsets and serialize prepared weights. Keep dynamic operations on the interpreter. Produce deterministic output and test cross-compilation, binary size, build time and portability. Avoid executing model-supplied code.

**Proceed when** two complete models show either 20% lower end-to-end latency or 30% lower startup time with under 10% extra resident memory, acceptable distribution size and identical validation outcomes. If preparation alone wins, retain a prepared-model cache and stop code generation.

## Phase 10 — Low-bit research and release decision (months 9–12+)

Evaluate [LastKV](https://github.com/Zefan-Cai/LastKV) only with a compatible checkpoint and export. Preserve local windows and donor-layer dependencies. Compare total memory, long-context quality and latency with ordinary decoding. Never substitute shared layers in a conventional model without validation.

**Evaluate lookup tables separately for low-bit models.** [T-MAC](https://arxiv.org/abs/2407.00088). Compare with lowbit.go using real MatMulNBits exports and include table construction cost.

**Entry condition** — at least one real workload is demonstrably bandwidth-limited and a suitable licensed calibration and evaluation set exists. Run this independently of Phase 9 if compilation was skipped.

**Deliverable** — a reproducible comparison of FP32, conventional INT8, direct INT4 and lookup-based inference. Compare bytes moved, dequantization cost, task metrics, energy per inference where measurable and end-to-end latency on both architectures. Test mixed precision or ternary weights only if the simpler approach meets its accuracy budget. Publish negative results and distinguish application of existing work from new research.

**Release decision** — propose a supported deployment profile only after passing the correctness suite and a 24-hour concurrent soak without races, corruption or sustained memory growth. A candidate competitive target is a balanced latency ratio at most 1.5× ORT with no family above 2×, or a separately demonstrated deployment advantage such as 30% less cold-start time or peak memory for a named workload. If neither holds, narrow the supported use case, publish the limits and defer expansion.

## Review cadence

At each monthly review record the revision, reproducible command, raw results, task metrics, remaining risks and a decision to proceed, revise, stop or skip. Keep experiments isolated until they clear their gates. Rebaseline when hardware or dependencies change and retain the prior results for comparison.
