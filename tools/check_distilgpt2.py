"""Generate DistilGPT2 decoder fixtures from a pinned, local safetensors file."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as rt

SHA = "e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b"
CAP = 256


def export(root, fixed):
    with (root / "weights.safetensors").open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    nodes, params = [], {}
    inputs = [h.make_tensor_value_info(name, T.INT64, [1, "S"]) for name in ("ids", "pos")]
    outputs = [h.make_tensor_value_info("logits", T.FLOAT, [1, 50257])]
    if fixed:
        inputs.append(h.make_tensor_value_info("length", T.INT32, [1]))

    def weight(key):
        name = "transformer." + key
        meta = header[name]
        if meta["dtype"] != "F32":
            raise ValueError(name)
        start, end = meta["data_offsets"]
        tensor = T(name=name, data_type=T.FLOAT, dims=meta["shape"], data_location=T.EXTERNAL)
        for k, v in (("location", "weights.safetensors"), ("offset", 8+size+start),
                     ("length", end-start)):
            tensor.external_data.add(key=k, value=str(v))
        params[name] = tensor
        return name

    def op(kind, *args, **attrs):
        name = f"x{len(nodes)}"
        nodes.append(h.make_node(kind, list(args), [name], **attrs))
        return name

    def norm(x, key):
        return op("LayerNormalization", x, weight(key+".weight"), weight(key+".bias"))

    def linear(x, key):
        return op("Add", op("MatMul", x, weight(key+".weight")), weight(key+".bias"))

    embedding = weight("wte.weight")
    x = op("Add", op("Gather", embedding, "ids"), op("Gather", weight("wpe.weight"), "pos"))
    for i in range(6):
        base = f"h.{i}."
        args = [norm(x, base+"ln_1"), weight(base+"attn.c_attn.weight"),
                weight(base+"attn.c_attn.bias")]
        shape = [2, 1, 12, CAP if fixed else "S", 64]
        if fixed:
            inputs.append(h.make_tensor_value_info(f"past{i}", T.FLOAT, shape))
            args.extend(["", f"past{i}", "", "length"])
        att, present = f"att{i}", f"present{i}"
        outputs.append(h.make_tensor_value_info(present, T.FLOAT, shape))
        nodes.append(h.make_node("Attention", args, [att, present], domain="com.microsoft",
                                 num_heads=12, unidirectional=1, past_present_share_buffer=int(fixed)))
        x = op("Add", x, linear(att, base+"attn.c_proj"))
        up = linear(norm(x, base+"ln_2"), base+"mlp.c_fc")
        x = op("Add", x, linear(op("Gelu", up, approximate="tanh"), base+"mlp.c_proj"))
    params["last"] = nh.from_array(np.array(-1, np.int64), "last")
    last = op("Gather", norm(x, "ln_f"), "last", axis=1)
    nodes.append(h.make_node("Gemm", [last, embedding], ["logits"], transB=1))
    graph = h.make_graph(nodes, "distilgpt2", inputs, outputs, list(params.values()))
    model = h.make_model(graph, ir_version=9, opset_imports=[
        h.make_opsetid("", 20), h.make_opsetid("com.microsoft", 1)])
    path = root / ("fixed.onnx" if fixed else "full.onnx")
    onnx.save(model, path)
    onnx.checker.check_model(str(path))


def generate(root):
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    session = rt.InferenceSession(str(root / "full.onnx"), opts, providers=["CPUExecutionProvider"])
    for tokens in ([7454, 2402, 257, 640], [32, 1310, 2576, 1043, 257, 2266, 2613, 287, 262, 3952, 13]):
        folder = root / str(len(tokens))
        folder.mkdir()
        logits = []
        cache = np.zeros((8, 6, 2, 1, 12, CAP, 64), np.float32)
        for step in range(8):
            result = session.run(None, {"ids": np.array([tokens], np.int64),
                                        "pos": np.arange(len(tokens), dtype=np.int64)[None]})
            logits.append(result[0].ravel())
            cache[step, ..., :len(tokens), :] = np.stack(result[1:])
            tokens.append(int(result[0].argmax()))
        np.save(folder / "tokens.npy", np.array(tokens, np.int64))
        np.save(folder / "logits.npy", np.stack(logits))
        np.save(folder / "cache.npy", cache)


if __name__ == "__main__":
    checkpoint, root = map(Path, sys.argv[1:])
    root.mkdir()
    target = root / "weights.safetensors"
    shutil.copyfile(checkpoint, target)
    with target.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("unexpected DistilGPT2 checkpoint")
    rt.disable_telemetry_events()
    export(root, False)
    export(root, True)
    generate(root)
