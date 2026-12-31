"""Screen numerical variants on independent prompts using the TinyStories export."""
import argparse
import copy
import csv
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as rt

from trace_decoder import errors, evaluate64, run_go, session

# Fixed GPT-2 vocabulary IDs from the TinyStories tokenizer. No generated continuations.
PROMPTS = {
    "park": [32, 1310, 2576, 1043, 257, 2266, 2613, 287, 262, 3952, 13],
    "river": [3198, 1110, 257, 3290, 1816, 284, 262, 7850, 13],
    "house": [464, 1468, 582, 550, 257, 1402, 2156, 1474, 262, 5417, 13],
    "boat": [13787, 290, 465, 6621, 2227, 284, 1382, 257, 8848, 13],
    "rain": [1026, 373, 43079, 290, 262, 1751, 547, 2712, 2641, 13],
    "cat": [3666, 3797, 7832, 284, 3993, 319, 262, 4171, 5118, 13],
    "bird": [2215, 262, 4252, 1625, 510, 11, 257, 6512, 2540, 284, 1702, 13],
    "tree": [1858, 373, 257, 1263, 4077, 5509, 2157, 262, 1524, 13],
}


def residual_first(model):
    """Test (projection + skip) + bias at the 16 residual sites only."""
    trial = copy.deepcopy(model)
    nodes = trial.graph.node
    params = {t.name for t in trial.graph.initializer}
    changes = 0
    for i in range(2, len(nodes)):
        projection, bias, skip = nodes[i-2:i+1]
        if (projection.op_type == "MatMul" and bias.op_type == skip.op_type == "Add"
                and bias.input[0] == projection.output[0] and bias.input[1] in params
                and skip.input[1] == bias.output[0]):
            bias.input[1], skip.input[0] = skip.input[0], bias.input[1]
            changes += 1
    if changes != 16:
        raise ValueError(f"expected 16 residual sites, got {changes}")
    onnx.checker.check_model(trial)
    return trial


def screen(args, folder):
    path = args.fixture / "full.onnx"
    model = onnx.load(path)
    reordered = residual_first(model)
    ref = session(path)
    options = rt.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    unfused = rt.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["prompt", "variant", "outside", "max_vs_ort", "rms_vs_fp64",
                     "max_vs_fp64", "top1", "ort_top1"])
    for name, ids in PROMPTS.items():
        feeds = {"ids": np.array([ids], np.int64), "pos": np.arange(len(ids), dtype=np.int64)[None]}
        exact = evaluate64(model, feeds)["logits"]
        np.testing.assert_allclose(evaluate64(reordered, feeds)["logits"], exact,
                                   rtol=1e-10, atol=1e-10)
        target = ref.run(["logits"], feeds)[0]
        results = {"ort": target, "ort_no_opt": unfused.run(["logits"], feeds)[0]}
        for label, binary, graph in [
            ("base", args.base, model), ("norm64", args.wide, model),
            ("skip_first", args.base, reordered), ("both", args.wide, reordered)
        ]:
            results[label] = run_go(binary, graph, feeds, folder)["logits"]
        for label, logits in results.items():
            maximum, count = errors(logits, target)
            fp64_max, _ = errors(logits, exact)
            rms = np.sqrt(np.mean((logits - exact)**2))
            writer.writerow([name, label, count, maximum, rms, fp64_max,
                             logits.argmax(), target.argmax()])
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture", "base", "wide"):
        parser.add_argument(key, type=Path)
    rt.disable_telemetry_events()
    with tempfile.TemporaryDirectory() as work:
        screen(parser.parse_args(), Path(work))
