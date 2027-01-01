"""Export the pinned TinyStories-1M checkpoint and generate full-prefix ORT references."""
import hashlib
from pathlib import Path
import sys
import zipfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as rt

SHA = "07f9609ea882b8163ff3b23d40e2b82cb715d409631beb15c84b164f3877dae7"
CAP = 256  # GPT-Neo's local layers see the whole prefix only up to this limit.


def export(archive, dest, fixed):
    nodes, params = [], []
    inputs = [h.make_tensor_value_info(name, T.INT64, [1, "S"]) for name in ("ids", "pos")]
    outputs = [h.make_tensor_value_info("logits", T.FLOAT, [1, 1, 50257])]
    if fixed:
        inputs.append(h.make_tensor_value_info("length", T.INT32, [1]))

    def data(i, *shape):
        # Read only numeric ZIP members. Never deserialize executable pickle data.
        return np.frombuffer(archive.read(f"pytorch_model/data/{i}"), "<f4").reshape(shape)

    def const(value):
        name = f"w{len(params)}"
        params.append(nh.from_array(value, name))
        return name

    def op(kind, *args, **attrs):
        name = f"x{len(nodes)}"
        nodes.append(h.make_node(kind, list(args), [name], **attrs))
        return name

    def norm(x, i):
        return op("LayerNormalization", x, const(data(i, 64)), const(data(i+1, 64)))

    def linear(x, i, rows, cols):
        return op("Add", op("MatMul", x, const(data(i, cols, rows).T)), const(data(i+1, cols)))

    embeddings = data(0, 50257, 64)
    x = op("Add", op("Gather", const(embeddings), "ids"),
           op("Gather", const(data(1, 2048, 64)), "pos"))
    for layer in range(8):
        i = 2 + 15 * layer
        # Each layer stores LN, two mask buffers, K/V/Q, output, LN and MLP.
        qkv = np.concatenate([data(i+j, 64, 64).T for j in (6, 4, 5)], axis=1)
        args = [norm(x, i), const(qkv), const(np.zeros(192, np.float32))]
        shape = [2, 1, 16, CAP if fixed else "S", 4]
        if fixed:
            inputs.append(h.make_tensor_value_info(f"past{layer}", T.FLOAT, shape))
            args.extend(["", f"past{layer}", "", "length"])
        att, present = f"att{layer}", f"present{layer}"
        outputs.append(h.make_tensor_value_info(present, T.FLOAT, shape))
        nodes.append(h.make_node("Attention", args, [att, present], domain="com.microsoft",
                                 num_heads=16, scale=1., unidirectional=1,
                                 past_present_share_buffer=int(fixed)))
        x = op("Add", x, linear(att, i+7, 64, 64))
        up = linear(norm(x, i+9), i+11, 64, 256)
        x = op("Add", x, linear(op("Gelu", up, approximate="tanh"), i+13, 256, 64))
    last = op("Gather", norm(x, 122), const(np.array([-1], np.int64)), axis=1)
    nodes.append(h.make_node("MatMul", [last, const(embeddings.T)], ["logits"]))
    graph = h.make_graph(nodes, "stories", inputs, outputs, params)
    model = h.make_model(graph, ir_version=9, opset_imports=[
        h.make_opsetid("", 20), h.make_opsetid("com.microsoft", 1)])
    onnx.checker.check_model(model)
    onnx.save(model, dest)


def generate(root):
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    session = rt.InferenceSession(str(root / "full.onnx"), opts, providers=["CPUExecutionProvider"])
    # GPT-2 token IDs for "Once upon a time".
    tokens = [7454, 2402, 257, 640]
    for prompt in (4, 225):
        while len(tokens) < prompt:
            feeds = {"ids": np.array([tokens], np.int64),
                     "pos": np.arange(len(tokens), dtype=np.int64)[None]}
            tokens.append(int(session.run(["logits"], feeds)[0].argmax()))
        logits = []
        cache = np.zeros((32, 8, 2, 1, 16, CAP, 4), dtype=np.float32)
        for step in range(32):
            result = session.run(None, {"ids": np.array([tokens], np.int64),
                                        "pos": np.arange(len(tokens), dtype=np.int64)[None]})
            logits.append(result[0].ravel())
            cache[step, ..., :len(tokens), :] = np.stack(result[1:])
            tokens.append(int(result[0].argmax()))
        folder = root / str(prompt)
        folder.mkdir()
        np.save(folder / "tokens.npy", np.array(tokens, np.int64))
        np.save(folder / "logits.npy", np.stack(logits))
        np.save(folder / "cache.npy", cache)


if __name__ == "__main__":
    checkpoint, root = map(Path, sys.argv[1:])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected TinyStories-1M checkpoint")
    root.mkdir()
    rt.disable_telemetry_events()
    with zipfile.ZipFile(checkpoint) as archive:
        export(archive, root / "full.onnx", False)
        export(archive, root / "fixed.onnx", True)
    generate(root)
