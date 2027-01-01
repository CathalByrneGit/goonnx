"""Compare the two studies with ONNX Runtime on a separate input."""
import csv
from pathlib import Path
import sys
import tempfile

import numpy as np

from compare import compare_outputs, inputs, measure
from phase7 import FAMILIES

root, fused, pool = map(Path, sys.argv[1:])
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["worker", "model", "seed", "ort_version", "check", "max_error"])
for label, worker, models in [
    ("fused", fused, [m for family in FAMILIES.values() for m in family]),
    ("pool", pool, ["resnet"]),
]:
    for model in models:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for i, x in enumerate(inputs(root, model, 49)):
                np.save(directory / f"in{i}.npy", x)
            for engine in ("ort", "go"):
                result = measure(worker.resolve(), root / f"{model}.onnx", directory, engine, 1, 1)
                if "error" in result:
                    raise RuntimeError(result["error"])
                if engine == "ort":
                    version = result["version"]
            status, error = compare_outputs(directory, "go")
            writer.writerow([label, model, 49, version, status, error])
            if status != "pass":
                raise SystemExit(1)
