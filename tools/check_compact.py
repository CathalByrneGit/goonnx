"""Compare the heap and outputs of two benchworkers with the same INT4 export."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as rt

from compare import compare_outputs, inputs


def check(args, name, model):
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = rt.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    for seed in ((42, 43, 44) if name == "minilm" else (42,)):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            values = inputs(args.root, name, seed)
            for i, value in enumerate(values):
                np.save(folder / f"in{i}.npy", value)
            feeds = dict(zip([x.name for x in session.get_inputs()], values, strict=True))
            for i, value in enumerate(session.run(None, feeds)):
                np.save(folder / f"ort{i}.npy", value)
            variants = [("base", args.before), ("compact", args.after)]
            if seed == 43:
                variants.reverse()
            for label, binary in variants:
                raw = subprocess.check_output([binary.resolve(), "-heap", "-runs", "1",
                                               model, work], text=True)
                stats = json.loads(raw)
                for path in folder.glob("go*.npy"):
                    path.rename(folder / (label + path.name[2:]))
                status, error = compare_outputs(folder, label)
                print(name, seed, label, status, error, stats["loaded_heap_bytes"],
                      stats["peak_kib"], stats["before_kib"], flush=True)
                if status != "pass":
                    raise RuntimeError(f"{label} failed reference check")
            status, error = compare_outputs(folder, "compact", "base")
            print(name, seed, "paired", status, error, flush=True)
            if status != "pass" or error != 0:
                raise RuntimeError("Go outputs differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "root", "quantized"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    os.environ["GOMAXPROCS"] = "1"
    rt.disable_telemetry_events()
    for name in ("QLinearMatMul", "QLinearConv", "ConvInteger", "MatMulInteger", "MatMulNBits"):
        check(args, name, args.root / f"{name}.onnx")
    check(args, "minilm", args.quantized)
