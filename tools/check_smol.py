"""Export SmolLM2-135M in FP32 and generate full-prefix ORT references."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as rt

SHA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"


def export(path, root):
    with path.open("rb") as f, (root / "weights.bin").open("wb") as out:
        if hashlib.sha256(f.read()).hexdigest() != SHA:
            raise ValueError("unexpected checkpoint")
        f.seek(0)
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()
        params = []
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if meta["dtype"] != "BF16":
                raise ValueError(name)
            start, end = meta["data_offsets"]
            f.seek(base + start)
            bits = np.frombuffer(f.read(end-start), "<u2").astype("<u4") << 16
            tensor = T(name=name, data_type=T.FLOAT, dims=meta["shape"], data_location=T.EXTERNAL)
            for k, v in (("location", "weights.bin"), ("offset", out.tell()), ("length", bits.nbytes)):
                tensor.external_data.add(key=k, value=str(v))
            bits.tofile(out)
            params.append(tensor)

    nodes = []
    info = h.make_tensor_value_info
    inputs = [info(x, T.INT64, [1, "S"]) for x in ("ids", "pos")]
    outputs = [info("logits", T.FLOAT, [1, 1, 49152])]

    def const(x):
        name = f"c{len(params)}"
        params.append(nh.from_array(np.asarray(x), name))
        return name

    def op(kind, *args, **attrs):
        name = f"x{len(nodes)}"
        nodes.append(h.make_node(kind, list(args), [name], **attrs))
        return name

    axis = const(np.array([-1], np.int64))
    eps = const(np.float32(1e-5))

    def norm(x, weight):
        var = op("ReduceMean", op("Mul", x, x), axis, keepdims=1)
        return op("Mul", op("Div", x, op("Sqrt", op("Add", var, eps))), weight)

    def linear(x, name):
        return op("MatMul", x, op("Transpose", name, perm=[1, 0]))

    # Llama rotates corresponding dimensions in the two halves of each head.
    angle = np.arange(256)[:, None] * 100000. ** (-np.arange(32) / 32)
    angle = np.tile(angle, (1, 2))[:, None, :]
    cos = op("Gather", const(np.cos(angle).astype("f")), "pos")
    sin = op("Gather", const((np.sin(angle)*np.repeat([-1, 1], 32)).astype("f")), "pos")
    perm = const(np.roll(np.arange(64, dtype=np.int64), 32))

    def rope(x, heads):
        y = op("Reshape", x, const(np.array([1, -1, heads, 64], np.int64)))
        rot = op("Mul", op("Gather", y, perm, axis=3), sin)
        return op("Reshape", op("Add", op("Mul", y, cos), rot),
                  const(np.array([1, -1, heads*64], np.int64)))

    embedding = "model.embed_tokens.weight"
    x = op("Gather", embedding, "ids")
    for layer in range(30):
        p = f"model.layers.{layer}."
        a = p + "self_attn."
        z = norm(x, p + "input_layernorm.weight")
        q = rope(linear(z, a + "q_proj.weight"), 9)
        k = rope(linear(z, a + "k_proj.weight"), 3)
        v = linear(z, a + "v_proj.weight")
        past = [f"past{j}" for j in (2*layer, 2*layer+1)]
        present = [s.replace("past", "present") for s in past]
        inputs.extend(info(s, T.FLOAT, [1, 3, "P", 64]) for s in past)
        outputs.extend(info(s, T.FLOAT, [1, 3, "L", 64]) for s in present)
        att = f"att{layer}"
        nodes.append(h.make_node("Attention", [q, k, v, "", *past], [att, *present],
                                 q_num_heads=9, kv_num_heads=3, is_causal=1))
        x = op("Add", x, linear(att, a + "o_proj.weight"))
        z = norm(x, p + "post_attention_layernorm.weight")
        m = p + "mlp."
        gate = linear(z, m + "gate_proj.weight")
        up = linear(z, m + "up_proj.weight")
        hidden = op("Mul", op("Mul", gate, op("Sigmoid", gate)), up)
        x = op("Add", x, linear(hidden, m + "down_proj.weight"))
    last = norm(op("Gather", x, axis, axis=1), "model.norm.weight")
    nodes.append(h.make_node("MatMul", [last, op("Transpose", embedding, perm=[1, 0])], ["logits"]))
    for mode in ("cached", "full"):
        if mode == "full":
            for node in nodes:
                if node.op_type == "Attention":
                    del node.input[3:]
                    del node.output[1:]
            inputs, outputs = inputs[:2], outputs[:1]
        graph = h.make_graph(nodes, mode, inputs, outputs, params)
        model = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 23)])
        dest = root / (mode + ".onnx")
        onnx.save(model, dest)
        onnx.checker.check_model(str(dest))


def generate(root):
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    session = rt.InferenceSession(str(root / "full.onnx"), opts, providers=["CPUExecutionProvider"])
    for prompt in (4, 64):
        tokens = [0, 1234, 567, 890] + [(i*7919) % 49152 for i in range(4, prompt)]
        logits = []
        for _ in range(8):
            feeds = {"ids": np.array([tokens], np.int64), "pos": np.arange(len(tokens))[None]}
            y = session.run(None, feeds)[0].reshape(-1)
            logits.append(y)
            tokens.append(int(y.argmax()))
        np.save(root / f"tokens{prompt}.npy", np.array(tokens, np.int64))
        np.save(root / f"logits{prompt}.npy", np.stack(logits))
        print(prompt, tokens[prompt:])


if __name__ == "__main__":
    root = Path(sys.argv[2])
    root.mkdir(exist_ok=True)
    export(Path(sys.argv[1]), root)
    generate(root)
