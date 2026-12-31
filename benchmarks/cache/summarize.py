"""Write paired BenchmarkPanelGEMM timings in ns/op to stdout."""
import csv
from pathlib import Path
import statistics
import sys


def timings(path, mode):
    result = {}
    for line in path.read_text().splitlines():
        if line.startswith("BenchmarkPanelGEMM/"):
            name, _, value, unit, *_ = line.split()
            _, model, kind, shape = name.split("/")
            if kind != mode or unit != "ns/op" or (model, shape) in result:
                raise ValueError(f"unexpected benchmark in {path}: {line}")
            result[model, shape] = float(value)
    if not result:
        raise ValueError(f"no measurements in {path}")
    return result


def summarize(root):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["path", "model", "MxNxK", "round", "base_ns", "blocked_ns"])
    for mode in ("dynamic", "prepacked"):
        ratios = {}
        for r in range(1, 7):
            base = timings(root / f"{mode}.{r}.base.txt", mode)
            trial = timings(root / f"{mode}.{r}.{mode}.txt", mode)
            if base.keys() != trial.keys() or (r > 1 and base.keys() != ratios.keys()):
                raise ValueError(f"incomplete {mode} round {r}")
            for key, ns in base.items():
                writer.writerow([mode, *key, r, ns, trial[key]])
                ratios.setdefault(key, []).append(trial[key] / ns)
        for (model, shape), samples in ratios.items():
            print(mode, model, shape, f"{statistics.median(samples):.3f}x",
                  f"{sum(x < 1 for x in samples)}/6 wins", file=sys.stderr)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
