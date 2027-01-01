"""Validate the transfer and load logs before reporting their results."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from phase7 import FAMILIES


def transfer(data):
    rows = data["Samples"]
    if [r["Seed"] for r in rows] != [54]*10 + [55]*10:
        raise ValueError("incomplete seed groups")
    changes = []
    outside = []
    for r in rows:
        if not 0 < r["Ops"] <= r["Wall"]:
            raise ValueError("invalid operator timing")
        outside.append(100*(1-r["Ops"]/r["Wall"]))
        for key in ("Default", "Hybrid"):
            if (r[key] > 0) != bool(data["Choices"]) or r[key] < 0:
                raise ValueError("invalid comparison timing")
    failures = sum(not r["Match"] for r in rows)
    if data["Choices"] and not failures:
        for seed in (54, 55):
            medians = [np.median([r[k] for r in rows if r["Seed"] == seed])
                       for k in ("Default", "Hybrid")]
            changes.append(round(100*(medians[1]/medians[0]-1), 2))
    return [len(data["Choices"]), failures, round(np.median(outside), 3),
            *(changes or ["", ""])]


def load_result(data, limit):
    rows = data["Samples"]
    if data["Limit"] != limit or len(rows) != 128 or data["Bytes"] < 0:
        raise ValueError("wrong load configuration")
    if any(not 0 <= r["Wait"] < r["Total"] <= data["WallNS"] for r in rows):
        raise ValueError("invalid queued inference timing")
    ms = np.array([r["Total"] for r in rows])/1e6
    wait = np.array([r["Wait"] for r in rows])/1e6
    return [limit, round(len(rows)*1e9/data["WallNS"], 2),
            *np.round(np.percentile(ms, [50, 95]), 2), round(np.median(wait), 2),
            round(data["Bytes"]/len(rows))]


def report(folder):
    def read(name):
        return json.loads((folder / f"{name}.json").read_text())

    networks = [[m, *transfer(read(m))] for models in FAMILIES.values() for m in models]
    load = [[i, *load_result(read(f"load{i}"), n)] for i, n in enumerate((16, 2, 2, 16))]
    for file, header, rows in [
        ("models", "model choices mismatches outside_ops_pct seed54_pct seed55_pct", networks),
        ("load", "round limit requests_s median_ms p95_ms median_wait_ms alloc_bytes_request", load),
    ]:
        with (folder / f"{file}.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
