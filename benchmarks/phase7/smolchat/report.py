"""Convert alternating SmolLM2 replays to CSV and report paired ratios."""
import csv
import json
from pathlib import Path
import statistics
import sys

logs = Path(sys.argv[1])
ref = json.loads(Path("demo/session/testdata/smol_ref.json").read_text())
tokens = ref["greedy"]
prompt = len(ref["prompt_ids"])
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["kernel", "pair", "step", "positions", "cache_bytes", "run_ns", "token"])
times = {}
for mode in ("old", "new"):
    lines = (logs / f"{mode}.log").read_text().splitlines()
    rows = [line.split("smol,", 1)[1] for line in lines if "smol," in line]
    if lines.count("PASS") != 6 or len(rows) != 6 * len(tokens):
        raise ValueError(f"{mode}: expected six complete successful runs")
    times[mode] = []
    for pair in range(6):
        ns = []
        for step, token in enumerate(tokens):
            values = list(map(int, rows[pair * len(tokens) + step].split(",")))
            positions = prompt + step
            if (values[:3] != [step, positions, positions * 60 * 3 * 64 * 4]
                    or len(values) != 5 or values[3] <= 0 or values[4] != token):
                raise ValueError(f"{mode} pair {pair} step {step}: invalid measurement")
            writer.writerow([mode, pair, *values])
            ns.append(values[3])
        times[mode].append((ns[0], statistics.median(ns[1:]), max(ns[1:])))
for idx, name in enumerate(("prefill", "decode median", "decode maximum")):
    old, new = [[r[idx] for r in times[m]] for m in ("old", "new")]
    ratio = statistics.geometric_mean(b / a for a, b in zip(old, new))
    print(name, "median ms", statistics.median(old)/1e6, statistics.median(new)/1e6,
          "paired change", f"{ratio-1:+.1%}", "speedup", round(1/ratio, 3), file=sys.stderr)
