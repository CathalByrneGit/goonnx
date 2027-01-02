#!/bin/sh
# Go 1.27 and Node. Run from the repository root with both pinned demo models.
set -eu
work=$(mktemp -d)
git archive 078be4c | tar -x -C "$work"
export GOOS=js GOARCH=wasm GOEXPERIMENT=simd
(cd "$work" && go test -c -o "$work/before.wasm" .)
go test -c -o "$work/after.wasm" .
for mode in before after after before; do
  env -i PATH="$PATH" HOME="$HOME" GOONNX_DECODE_REPLAY=1 \
    GOONNX_SPEECH_DIR="${GOONNX_SPEECH_DIR:-demo/models/fetched/transcribe}" \
    "$(go env GOROOT)/lib/wasm/go_js_wasm_exec" "$work/$mode.wasm" \
    -test.run '^TestDecodeLocality$' -test.v >>"$work/$mode.log" || {
      tail -20 "$work/$mode.log" >&2
      exit 1
    }
done
python3 benchmarks/phase10/avx2/report.py "$work" 2
