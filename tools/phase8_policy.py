"""Summarize the two ResNet policy studies from TestPhase8Policies."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def summarize(rows, load, reverse=False):
    modes = ["default", "panels", "winograd", "hybrid", "tuned"]
    if reverse:
        modes[1:] = reversed(modes[1:])
    if load:
        expected = [(c, r, 52 + r // 2, 1 + (r+j) % 2, "default")
                    for c in (1, 4, 16) for r in range(4) for j in range(2)]
        size = 16
    else:
        expected = [(1, r, seed, 1, modes[(r+1+j) % 5])
                    for seed in (52, 53) for r in range(15) for j in range(5)]
        size = 1
    keys = [(x["Callers"], x["Round"], x["Seed"], x["Workers"], x["Mode"]) for x in rows]
    if keys != expected:
        raise ValueError("incomplete or out-of-order policy study")
    for x in rows:
        times = x["Samples"]
        if (len(times) != size or not np.isfinite(times).all() or min(times) <= 0
                or not np.isfinite(x["WallNS"]) or x["WallNS"] < max(times)):
            raise ValueError("invalid timings")
    if load:
        yield ["callers", "workers", "requests_s", "median_ms", "p95_ms", "alloc_bytes_request"]
        for callers in (1, 4, 16):
            for workers in (1, 2):
                group = [x for x in rows if x["Callers"] == callers and x["Workers"] == workers]
                ns = np.concatenate([x["Samples"] for x in group])
                throughput = len(ns)*1e9/sum(x["WallNS"] for x in group)
                yield [callers, workers, round(throughput, 2),
                       *np.round(np.percentile(ns, [50, 95])/1e6, 2),
                       round(sum(x["AllocBytes"] for x in group)/len(ns))]
    else:
        yield ["mode", "seed52_median_pct", "seed53_median_pct", "median_pct", "p95_pct"]
        for mode in modes:
            stats = np.array([np.percentile([x["WallNS"] for x in rows
                                             if x["Mode"] == mode and x["Seed"] == seed],
                                            [50, 95]) for seed in (52, 53)])
            if mode == "default":
                base = stats
            ratios = stats/base
            mean = np.exp(np.mean(np.log(ratios), axis=0))
            yield [mode, *np.round(100*(ratios[:, 0]-1), 2), *np.round(100*(mean-1), 2)]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for name in ("fixed", "reverse", "load"):
        rows = json.loads((folder / f"{name}.json").read_text())
        result = list(summarize(rows, name == "load", name == "reverse"))
        with (folder / f"{name}.csv").open("w") as f:
            csv.writer(f, lineterminator="\n").writerows(result)
