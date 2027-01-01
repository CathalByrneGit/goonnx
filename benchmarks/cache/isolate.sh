#!/usr/bin/env bash
# Run from the repository root with a fresh output directory.
set -euo pipefail
out=$(mkdir "${1:?supply a new output directory}" && cd "$1" && pwd)
export GOMAXPROCS=1
for mode in base dynamic prepacked; do
    opts=()
    if [[ $mode != base ]]; then
        file=gemm.go
        if [[ $mode == prepacked ]]; then file=packed.go; fi
        mkdir "$out/$mode"
        cp "$file" "$out/$mode/"
        (cd "$out/$mode" && GIT_CEILING_DIRECTORIES="$out" git apply --unidiff-zero --include="$file") < benchmarks/cache/blocked.patch
        if cmp -s "$file" "$out/$mode/$file"; then echo "Missing $mode patch" >&2; exit 1; fi
        python3 - "$file" "$out/$mode/$file" <<'PY' > "$out/$mode.json"
import json, os, sys
print(json.dumps({"Replace": {os.path.abspath(sys.argv[1]): sys.argv[2]}}))
PY
        opts=(-overlay="$out/$mode.json")
    fi
    go test "${opts[@]}" -c -o "$out/$mode.test"
    "$out/$mode.test" -test.run 'TestDenseTraversal|TestPreparedDense'
    go build "${opts[@]}" -o "$out/$mode.worker" ./tools/benchworker
done
for round in {1..6}; do
    for mode in dynamic prepacked; do
        order=(base "$mode")
        if ((round % 2 == 0)); then order=("$mode" base); fi
        for variant in "${order[@]}"; do
            "$out/$variant.test" -test.run '^$' -test.bench "^BenchmarkPanelGEMM$/.*/^$mode$" -test.benchtime 80ms > "$out/$mode.$round.$variant.txt"
        done
    done
done
