#!/bin/sh
# Run from the repository root with the pinned demo fixtures installed.
set -eu
work=$(mktemp -d)
git archive 5582236 | tar -x -C "$work"
cp phase10_test.go "$work/"
(cd "$work" && go test -c -o "$work/before" .)
go test -c -o "$work/after" .
export GOONNX_SPEECH_DIR="${GOONNX_SPEECH_DIR:-demo/models/fetched/transcribe}"
export GOONNX_DECODE_REPLAY=1 GOMAXPROCS=1
for mode in before after after before before after after before; do
  taskset -c "${CPU:-0}" "$work/$mode" -test.run '^TestDecodeLocality$' -test.v >>"$work/$mode.log" || {
    tail -20 "$work/$mode.log" >&2
    exit 1
  }
done
python3 benchmarks/phase10/avx2/report.py "$work"
