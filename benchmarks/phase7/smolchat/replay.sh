#!/bin/sh
# Run from the repository root with the pinned demo model installed.
set -eu
model=demo/models/fetched/smol/model_q4f16.onnx
echo "9358cd4ce037c304621f8c194a525607ae7c5ea73239fcae4c21bd02f2e34ff7  $model" | sha256sum -c - >&2
work=$(mktemp -d)
git archive 2ea10da | tar -x -C "$work"
cp demo/session/smol_test.go "$work/demo/session/"
(cd "$work" && go test -c -o "$work/new" ./demo/session)
git show 9ed199a^:lowbit.go >"$work/lowbit.go"
(cd "$work" && go test -c -o "$work/old" ./demo/session)
for mode in old new new old old new new old old new new old; do
  (cd demo/session && GOMAXPROCS=1 taskset -c "${CPU:-0}" "$work/$mode" -test.run '^TestSmolMatchesORT$' -test.v) >>"$work/$mode.log" || {
    tail -20 "$work/$mode.log" >&2
    exit 1
  }
done
python3 benchmarks/phase7/smolchat/report.py "$work"
