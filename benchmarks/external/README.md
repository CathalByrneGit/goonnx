# Shared external weight files

A model can place many initializers in one file. Previously each initializer read that entire file. The loader now checks dimensions and byte ranges, reads only the needed bytes and reuses a 4 KiB buffer when hashing decoded values for the tuning key. An absent or zero length retains the existing convention of allowing the remaining file. External files must be regular files under the model directory. Paths or symlinks escaping that directory are rejected.

## MobileNetV2

[Four alternating rounds](mobile.jsonl) compared 6c4ebae and the updated worker on the same external export (13,951,264 weight bytes), one worker on CPU 0, shared AMD EPYC 9V74, Go 1.26.1.

| Median across processes | Previous | Updated |
| --- | ---: | ---: |
| Model load | 682.29 ms | 98.22 ms |
| Process peak through inference | 63.37 MiB | 42.37 MiB |

Load time improved in every pair. The host was shared and filesystem caches were uncontrolled. These numbers cover this external layout only. Peak memory includes inference. Steady-state inference speed and retained integer storage remain separate questions.

## Allocation benchmark

Eight equal initializers share one file, each with 65,536 values. The benchmark includes decoding and tuning identity generation. Medians from three runs of five iterations, [before](base12.txt) and [after](new12.txt).

| Type | Previous bytes allocated per load | Updated |
| --- | ---: | ---: |
| FP32 | 21,044,902 | 4,199,427 |
| UINT8 | 12,655,875 | 4,723,715 |

UINT8 values still expand to int64. The roadmap's quantized model memory gate remains open.

## Verification

[All 19 checks](reference.txt) compared goonnx on external fixtures against ONNX Runtime on the original inline models. Columns give model, seed, external file bytes, status and maximum absolute error. The fixture converter moves tensor-valued Constant nodes into initializers for the OCR exports and normalizes typed initializer data. This work covers external initializers. It does not extend external attribute support.

Use the [benchmark setup](../../COMPETITIVE.md#reproduction-on-linux) and ONNX 1.24.0. Use the same toolchain for both workers. Copy external_test.go into the baseline worktree for the allocation benchmark only.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 6c4ebae
(cd "$tmp/base" && go build -o "$tmp/before" ./tools/benchworker)
go build -o "$tmp/after" ./tools/benchworker
python3 tools/external_fixtures.py bench-inputs "$tmp/fixtures" mobile resnet rec det minilm silero MatMulNBits
python3 tools/compare.py "$tmp/after" "$tmp/fixtures" "$tmp/mobile.jsonl" mobile --baseline "$tmp/before" --go-only --rounds 4 --runs 1
cp external_test.go "$tmp/base/"
for dir in "$tmp/base" .; do
  (cd "$dir" && go test -cpu 1 -run '^$' -bench ExternalInitializers -benchtime 5x -count 3)
done
```
