"""Validate output fingerprints before summarizing paired decode times."""
import json
from pathlib import Path
from statistics import median, geometric_mean
import sys

folder = Path(sys.argv[1])
pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
if pairs < 2 or pairs % 2:
    raise ValueError("expected an even number of pairs")
logs = {}
for mode in ("before", "after"):
    lines = (folder / f"{mode}.log").read_text().splitlines()
    if lines.count("PASS") != pairs:
        raise ValueError(f"{mode}: expected {pairs} complete runs")
    logs[mode] = [s.split("decode,", 1)[1].split(",", 2) for s in lines if "decode," in s]
    if [r[0] for r in logs[mode]] != ["smol", "transcribe"] * pairs:
        raise ValueError("unexpected models or run order")

for i, model in enumerate(("smol", "transcribe")):
    ref = json.loads(Path(f"demo/session/testdata/{model}_ref.json").read_text())
    steps = len(ref["greedy" if i == 0 else "tokens"]) - 1
    digest = logs["before"][i][1]
    ratios = []
    for pair in range(pairs):
        row = dict(model=model, pair=pair, sha256=digest)
        for mode, log in logs.items():
            _, fingerprint, raw = log[2*pair+i]
            times = json.loads(raw)
            if fingerprint != digest or len(times) != steps or not all(type(t) is int and t > 0 for t in times):
                raise ValueError(f"{model} pair {pair}: output or timing mismatch")
            row[mode] = times
        ratios.append(median(row["before"]) / median(row["after"]))
        print(json.dumps(row))
    print(model, "paired speedup", geometric_mean(ratios), "pairs", ratios, file=sys.stderr)
