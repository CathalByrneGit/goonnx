"""One-worker, held-out tuning screen. Run from the repository root."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from compare import inputs
from phase7 import FAMILIES


def summary(family, model, result):
    # Pooling raw samples across seeds can reverse both per-seed conclusions.
    changes, savings = [], []
    for seed in (50, 51):
        rows = [r for r in result["Pairs"] if r["Seed"] == seed]
        if len(rows) != 10:
            raise ValueError(f"{model}: expected ten pairs for seed {seed}")
        times = [[p[k] for p in rows] for k in ("DefaultNS", "TunedNS")]
        if not np.isfinite(times).all() or np.min(times) <= 0:
            raise ValueError("invalid inference times")
        stats = np.percentile(times, [50, 95], axis=1)
        changes.append(stats[:, 1] / stats[:, 0])
        savings.append(stats[0, 0] - stats[0, 1])
    ratios = np.exp(np.mean(np.log(changes), axis=0))
    plan, cost = result["Plan"], result["CalibrationNS"]
    count = len(plan["Choices"])
    calls = math.ceil(cost / min(savings)) if count and min(savings) > 0 else ""
    return [family, model, plan["Tested"], count, round(cost / 1e6, 2),
            *[round(100*(r-1), 2) for r in ratios], calls]


def main(root, dest):
    hashes = {Path(name).stem: digest for digest, name in
              (line.split() for line in Path("benchmarks/models.sha256").read_text().splitlines())}
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, (dest / "summary.csv").open("x") as f:
        work = Path(tmp)
        binary = work / "screen"
        subprocess.run(["go", "test", "-c", "-o", binary, "."], check=True)
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("family model tested retained calibration_ms median_change_pct p95_change_pct break_even_calls".split())
        for family, models in FAMILIES.items():
            for model in models:
                path = (root / f"{model}.onnx").resolve()
                if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[model]:
                    raise ValueError(f"{model} checkpoint mismatch")
                folder = work / model
                folder.mkdir()
                (folder / "model.onnx").symlink_to(path)
                for seed in (42, 50, 51):
                    for j, value in enumerate(inputs(root, model, seed)):
                        np.save(folder / f"{seed}-{j}.npy", value)
                env = dict(os.environ, GOONNX_PHASE8=str(folder), GOMAXPROCS="1")
                subprocess.run(["taskset", "-c", str(min(os.sched_getaffinity(0))), binary,
                                "-test.run", "^TestPhase8Screen$"], env=env, check=True)
                result = json.loads((folder / "result.json").read_text())
                with (dest / f"{model}.json").open("x") as out:
                    json.dump(result, out, indent=2)
                    out.write("\n")
                writer.writerow(summary(family, model, result))
                f.flush()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
