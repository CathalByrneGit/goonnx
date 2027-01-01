"""Summarize Linux ocrprofile JSONL traces. Times in milliseconds."""
import csv
import json
from pathlib import Path
import sys


def summarize(rows):
    if len(rows) < 40:
        raise ValueError("need at least 40 calls")
    ordered = sorted(rows, key=lambda x: x["wall_ns"])
    for row in ordered:
        if min(row["wall_ns"], row["cpu_ns"]) <= 0 or not row["ops_ns"]:
            raise ValueError("missing timing")
        if min(row["ops_ns"].values()) < 0 or sum(row["ops_ns"].values()) > row["wall_ns"]:
            raise ValueError("invalid operator timing")
    n = len(rows)
    for label, group in (("middle", ordered[2*n//5:3*n//5]), ("tail", ordered[19*n//20:])):
        def mean(fn):
            return sum(map(fn, group)) / len(group) / 1e6

        wall = mean(lambda r: r["wall_ns"])
        cpu = mean(lambda r: r["cpu_ns"])
        conv = mean(lambda r: r["ops_ns"].get("Conv", 0))
        other = mean(lambda r: sum(r["ops_ns"].values())) - conv
        times = (wall, cpu, wall-cpu, conv, other, wall-conv-other)
        yield [label, len(group), *(round(t, 4) for t in times),
               sum(r["gc_cycles"] > 0 for r in group)]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["trace", "group", "calls", "wall_ms", "cpu_ms", "wall_minus_cpu_ms",
                     "conv_ms", "other_ops_ms", "unattributed_ms", "calls_with_gc"])
    for path in map(Path, sys.argv[1:]):
        with path.open() as f:
            for summary in summarize(list(map(json.loads, f))):
                writer.writerow([path.stem, *summary])
