"""Diagnose TinyStories differences with full-graph and matched-input operator traces."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
import onnxruntime as rt


def session(path):
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    return rt.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def run_go(worker, model, feeds, folder):
    for i, inp in enumerate(model.graph.input):
        np.save(folder / f"in{i}.npy", np.ascontiguousarray(feeds[inp.name]))
    path = folder / "trace.onnx"
    onnx.save(model, path)
    for old in folder.glob("go*.npy"):
        old.unlink()
    subprocess.run([worker, "-runs", "1", path, folder], stdout=subprocess.DEVNULL, check=True)
    return {out.name: np.load(folder / f"go{i}.npy") for i, out in enumerate(model.graph.output)}


def errors(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("invalid output shape or nonfinite value")
    diff = np.abs(actual.astype(float) - expected)
    return float(diff.max()), int((diff > 1e-5 + 1e-4 * np.abs(expected.astype(float))).sum())


def evaluate64(model, feeds):
    """Independent arithmetic for the pinned full-prefix TinyStories export."""
    env = dict(feeds)
    for param in model.graph.initializer:
        x = onnx.numpy_helper.to_array(param)
        env[param.name] = x.astype(np.float64) if x.dtype.kind == "f" else x
    for node in model.graph.node:
        x, *args = (env[name] for name in node.input)
        attr = {a.name: h.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "Gather":
            y = np.take(x, args[0], axis=attr.get("axis", 0))
        elif node.op_type == "Add":
            y = x + args[0]
        elif node.op_type == "MatMul":
            y = x @ args[0]
        elif node.op_type == "LayerNormalization":
            centered = x - x.mean(axis=-1, keepdims=True)
            var = (centered ** 2).mean(axis=-1, keepdims=True)
            y = centered / np.sqrt(var + float(np.float32(1e-5))) * args[0] + args[1]
        elif node.op_type == "Gelu" and attr.get("approximate") == b"tanh":
            y = .5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x**3)))
        elif node.op_type == "Attention" and attr.get("unidirectional") == 1:
            batch, seq, hidden = x.shape
            heads = attr["num_heads"]
            packed = (x @ args[0] + args[1]).reshape(batch, seq, 3, heads, hidden // heads)
            q, k, v = packed.transpose(2, 0, 3, 1, 4)
            scores = (q @ k.swapaxes(-1, -2)) * attr["scale"]
            rows, cols = np.triu_indices(seq, 1)
            scores[..., rows, cols] = -np.inf
            prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
            prob /= prob.sum(axis=-1, keepdims=True)
            y = (prob @ v).transpose(0, 2, 1, 3).reshape(x.shape)
            env[node.output[1]] = np.stack((k, v))
        else:
            raise ValueError(f"unexpected operator {node.op_type}")
        env[node.output[0]] = y
    return env


def trace(args, folder):
    model = onnx.load(args.fixture / "full.onnx")
    original = onnx.load(args.fixture / "full.onnx")
    names = {out.name for out in model.graph.output}
    for node in model.graph.node:
        name = node.output[0]
        if name not in names:
            model.graph.output.append(h.make_tensor_value_info(name, T.FLOAT, [1, None, None]))
            names.add(name)
    path = folder / "trace.onnx"
    onnx.save(model, path)
    ort = session(path)
    prompt = 4 if args.length <= 35 else 225
    tokens = np.load(args.fixture / str(prompt) / "tokens.npy")[:args.length]
    inputs = {"ids": tokens[None], "pos": np.arange(args.length, dtype=np.int64)[None]}
    ref = dict(zip([x.name for x in ort.get_outputs()], ort.run(None, inputs), strict=True))
    go = run_go(args.worker, model, inputs, folder)
    fp64 = evaluate64(model, inputs)
    # Exposing intermediate outputs can inhibit graph fusions.
    plain_go = run_go(args.worker, original, inputs, folder)["logits"]
    plain_ort = session(args.fixture / "full.onnx").run(["logits"], inputs)[0]

    # Replace each internal edge with the value ORT observed on that edge.
    # This removes propagated upstream error while keeping each operator intact.
    added = set()
    for node in model.graph.node:
        for i, name in enumerate(node.input):
            if name in names:
                external = "ref_" + name
                if external not in added:
                    model.graph.input.append(h.make_tensor_value_info(external, T.FLOAT, ref[name].shape))
                    inputs[external] = ref[name]
                    added.add(external)
                node.input[i] = external
    local = run_go(args.worker, model, inputs, folder)
    replay = session(path)
    replayed = dict(zip([x.name for x in replay.get_outputs()], replay.run(None, inputs), strict=True))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["op", "output", "max_error", "outside", "local_max", "local_outside",
                     "go_vs_fp64", "ort_vs_fp64"])
    writer.writerow(["Untraced", "logits", *errors(plain_go, plain_ort), "", "",
                     errors(plain_go, fp64["logits"])[0], errors(plain_ort, fp64["logits"])[0]])
    writer.writerow(["TraceEffect", "go", *errors(go["logits"], plain_go), "", "", "", ""])
    writer.writerow(["TraceEffect", "ort", *errors(ref["logits"], plain_ort), "", "", "", ""])
    failures = []
    for node in model.graph.node:
        for name in node.output:
            isolated = errors(local[name], replayed[name])
            if isolated[1]:
                failures.append(name)
            writer.writerow([node.op_type, name, *errors(go[name], ref[name]),
                             *isolated, errors(go[name], fp64[name])[0],
                             errors(ref[name], fp64[name])[0]])

    if failures:
        raise SystemExit(f"Matched-input failures: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("length", type=int, choices=[4, 35, 225, 256])
    rt.disable_telemetry_events()
    with tempfile.TemporaryDirectory() as work:
        trace(parser.parse_args(), Path(work))
