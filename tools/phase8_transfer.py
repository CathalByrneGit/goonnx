"""Run from the repo root with the pinned inputs and a fresh output folder."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from compare import inputs
from phase7 import FAMILIES


def run(root, dest):
    hashes = {Path(n).stem: h for h, n in
              (s.split() for s in Path("benchmarks/models.sha256").read_text().splitlines())}
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        raise ValueError("two CPUs required")
    dest.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "study"
        subprocess.run(["go", "test", "-c", "-o", binary, "."], check=True)

        def measure(model, name, limit=""):
            folder = Path(tmp) / model
            n = 2 if limit else 1
            env = dict(os.environ, GOONNX_TRANSFER=str(folder), GOONNX_LIMIT=limit, GOMAXPROCS=str(n))
            subprocess.run(["taskset", "-c", ",".join(map(str, cpus[:n])), binary,
                            "-test.run", "^TestPhase8Transfer$"], env=env, check=True)
            (dest / f"{name}.json").write_bytes((folder / "result.json").read_bytes() + b"\n")

        for models in FAMILIES.values():
            for model in models:
                path = (root / f"{model}.onnx").resolve()
                if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[model]:
                    raise ValueError(model)
                folder = Path(tmp) / model
                folder.mkdir()
                (folder / "model.onnx").symlink_to(path)
                for seed in (42, 54, 55):
                    for i, x in enumerate(inputs(root, model, seed)):
                        np.save(folder / f"{seed}-{i}.npy", x)
                measure(model, model)
        for i, limit in enumerate(("16", "2", "2", "16")):
            measure("resnet", f"load{i}", limit)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
