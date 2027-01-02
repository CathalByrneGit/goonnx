"""Validate TestDecodeLocality CSV and summarize the two decoder probes."""
import csv
from statistics import geometric_mean, median
import sys


def summarize(rows):
    expected = {"smol": (210, 53084160), "transcribe": (37, 37748736)}
    groups = {name: [] for name in expected}
    for row in rows:
        name = row["model"]
        if name not in groups:
            raise ValueError("unexpected decoder")
        r = {k: int(v) for k, v in row.items() if k != "model"}
        if (r["round"] != len(groups[name]) or r["repeats"] != 4 or
                (r["layers"], r["packed_bytes"]) != expected[name]):
            raise ValueError("unexpected round or projection configuration")
        if not 0 < r["int4_ns"] <= r["decode_ns"] or min(
                r["cyclic_ns"], r["grouped_ns"], r["scan_ns"]) <= 0:
            raise ValueError("invalid timings")
        groups[name].append(r)
    if any(len(g) != 6 for g in groups.values()):
        raise ValueError("six pairs required per decoder")
    for name, g in groups.items():
        yield [name, round(median(r["decode_ns"] for r in g)/1e6, 2),
               round(100*median(r["int4_ns"]/r["decode_ns"] for r in g), 2),
               round(100*(geometric_mean(r["grouped_ns"]/r["cyclic_ns"] for r in g)-1), 2),
               sum(r["grouped_ns"] < r["cyclic_ns"] for r in g),
               round(100*median(r["scan_ns"]/r["cyclic_ns"] for r in g), 2)]


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        results = list(summarize(csv.DictReader(f)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("model decode_ms int4_pct grouped_change_pct grouped_wins scan_pct".split())
    writer.writerows(results)
