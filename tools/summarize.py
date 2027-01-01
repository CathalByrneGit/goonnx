"""Write the benchmark tables to stdout from a complete compare.py log."""
from collections import defaultdict
import json
from statistics import median
import sys

import numpy as np


def summarize(path):
    groups = defaultdict(list)
    with open(path) as log:
        for line in log:
            row = json.loads(line)
            groups[row["model"]].append(row)
    if not groups:
        raise ValueError("empty comparison")
    print("# Single-worker CPU results\n")
    print("See [method and interpretation](../COMPETITIVE.md) for scope and caveats. "
          "Each latency is the median of round medians, in milliseconds. "
          "The ratio divides goonnx latency by ONNX Runtime latency. Lower is better.\n")
    print("| Workload | goonnx | ORT | OpenVINO | Go / ORT |")
    print("|---|---:|---:|---:|---:|")
    details, profiles, issues = [], [], []
    for model, rows in groups.items():
        if len({r["sha256"] for r in rows}) != 1 or len({tuple(r["cpus"]) for r in rows}) != 1:
            raise ValueError(f"{model} contains different model versions or CPU sets")
        if sorted(r["round"] for r in rows) != list(range(3)):
            raise ValueError(f"{model} requires three rounds")
        medians, labels = {}, []
        for engine in ("go", "ort", "ov"):
            samples = [r[engine] for r in rows]
            bad = [x for x in samples if x.get("check") != "pass"]
            if bad:
                reason = bad[0].get("check", "error")
                labels.append(reason)
                issues.append(f"- {model} ({engine}) {bad[0].get('error', reason)}")
                continue
            def mid(key):
                return median(x[key] for x in samples)

            medians[engine] = mid("median_us") / 1000
            labels.append(f"{medians[engine]:.4f}")
            ns = [t for x in samples for t in x["ns"]]
            error = max(x["max_error"] for x in samples)
            details.append(
                f"| {model} | {engine} | {np.percentile(ns, 95)/1e6:.4f} | "
                f"{1e9/np.mean(ns):.1f} | {mid('load_ns')/1e6:.2f} | "
                f"{mid('first_ns')/1e6:.3f} | {mid('peak_kib')/1024:.1f} | {error:.3g} |")
            if engine == "go":
                profiles_ns = [x["profile_ns"] for x in samples]
                shares = {op: median(p.get(op, 0) / max(1, sum(p.values())) for p in profiles_ns)
                          for op in set().union(*profiles_ns)}
                top = sorted(shares, key=lambda k: (-shares[k], k))[:2]
                dominant = ", ".join(f"{k} {shares[k]:.0%}" for k in top)
                profiles.append(f"| {model} | {mid('allocs_per_run')} | "
                                f"{mid('bytes_per_run'):,} | {dominant} |")
        ratio = (f"{medians['go']/medians['ort']:.2f}×"
                 if 'go' in medians and 'ort' in medians else "—")
        print("|", model, "|", " | ".join(labels), "|", ratio, "|")
    if issues:
        print("\n## Excluded measurements\n")
        print("\n".join(issues))
    print("\n## Process and timing details\n")
    print("P95 and serial runs per second pool warm calls. Load, first call and peak "
          "process RSS are medians across launches. Error is maximum absolute deviation "
          "from ORT. Python process peaks include interpreter and imported libraries.\n")
    print("| Model | Engine | P95 ms | Runs/s | Load ms | First ms | Peak MiB | Max error |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    print("\n".join(details))
    print("\n## goonnx allocation and operator samples\n")
    print("Medians of per-process allocation averages and operator shares. "
          "Profile shares come from one additional call per process.\n")
    print("| Model | Allocations/run | Allocated bytes/run | Largest operator shares |")
    print("|---|---:|---:|---|")
    print("\n".join(profiles))


if __name__ == "__main__":
    summarize(sys.argv[1])
