"""Generate testdata/contrib: small graphs of ONNX Runtime contrib operators,
with inputs and ONNX Runtime CPU outputs saved as .npy files.

Run from the repository root: python -I tools/contrib_fixtures.py
"""
import os

import numpy as np
import onnx
from onnx import TensorProto, helper

OUT = os.path.join("testdata", "contrib")


def model(nodes, inputs, outputs, inits=()):
    g = helper.make_graph(nodes, "g", inputs, outputs, list(inits))
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
    m.ir_version = 10
    return m


def inspect_fixture():
    """One implemented contrib operator and one unknown one, for Inspect."""
    w = helper.make_tensor("w", TensorProto.UINT8, [4, 1, 8], np.zeros(32, np.uint8).tobytes(), raw=True)
    s = helper.make_tensor("s", TensorProto.FLOAT, [4], np.ones(4, np.float32))
    nodes = [
        helper.make_node("MatMulNBits", ["x", "w", "s"], ["y"], domain="com.microsoft", K=16, N=4, bits=4, block_size=16),
        helper.make_node("Nope", ["y"], ["z"], domain="com.microsoft"),
    ]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, None)
    onnx.save(model(nodes, [x], [z], [w, s]), os.path.join(OUT, "inspect.onnx"))


CASES = []
RNG = np.random.default_rng(7)


def save(name, m, feeds):
    """Save the model, its inputs in graph order, and ORT's outputs."""
    import onnxruntime as ort

    path = os.path.join(OUT, name + ".onnx")
    onnx.save(m, path)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = [o.name for o in m.graph.output]
    outs = sess.run(names, feeds)
    for i, vi in enumerate(m.graph.input):
        np.save(os.path.join(OUT, f"{name}_in{i}.npy"), feeds[vi.name])
    for j, o in enumerate(outs):
        np.save(os.path.join(OUT, f"{name}_out{j}.npy"), o)


def vi(name, arr):
    return helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(arr.dtype), arr.shape)


def out(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)


def f32(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def case(fn):
    CASES.append(fn)
    return fn


@case
def rms():
    for name, shape, axis in [("rms_basic", (2, 3, 8), -1), ("rms_axis", (2, 4, 3), 1)]:
        x = f32(*shape)
        g = f32(*shape[axis:]) if axis > 0 else f32(shape[-1])
        n = helper.make_node("SimplifiedLayerNormalization", ["x", "g"], ["y"], epsilon=1e-5, axis=axis, stash_type=1)
        save(name, model([n], [vi("x", x), vi("g", g)], [out("y")]), {"x": x, "g": g})


@case
def skip_rms():
    x, skip, g, b = f32(1, 5, 16), f32(1, 5, 16), f32(16), f32(16)
    n = helper.make_node("SkipSimplifiedLayerNormalization", ["x", "skip", "g"], ["y", "", "", "sum"], domain="com.microsoft", epsilon=1e-5)
    save("skip_rms", model([n], [vi("x", x), vi("skip", skip), vi("g", g)], [out("y"), out("sum")]), {"x": x, "skip": skip, "g": g})
    n = helper.make_node("SkipSimplifiedLayerNormalization", ["x", "skip", "g", "b"], ["y", "", "", "sum"], domain="com.microsoft", epsilon=1e-5)
    save("skip_rms_bias", model([n], [vi("x", x), vi("skip", skip), vi("g", g), vi("b", b)], [out("y"), out("sum")]), {"x": x, "skip": skip, "g": g, "b": b})


def rope_caches(max_pos, half):
    inv = 1.0 / (10000 ** (np.arange(half, dtype=np.float64) / half))
    ang = np.arange(max_pos, dtype=np.float64)[:, None] * inv[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


@case
def rope():
    cos, sin = rope_caches(16, 32)
    pos = np.array([[3, 4, 5, 6]], np.int64)
    for name, inter in [("rope_3d", 0), ("rope_interleaved", 1)]:
        x = f32(1, 4, 128)
        n = helper.make_node("RotaryEmbedding", ["x", "pos", "cos", "sin"], ["y"], domain="com.microsoft", interleaved=inter)
        save(name, model([n], [vi("x", x), vi("pos", pos), vi("cos", cos), vi("sin", sin)], [out("y")]),
             {"x": x, "pos": pos, "cos": cos, "sin": sin})
    cos4, sin4 = rope_caches(8, 4)
    x, pos = f32(2, 3, 64), np.array([[0, 1, 2], [5, 6, 7]], np.int64)
    n = helper.make_node("RotaryEmbedding", ["x", "pos", "cos", "sin"], ["y"], domain="com.microsoft", num_heads=4, rotary_embedding_dim=8)
    save("rope_partial", model([n], [vi("x", x), vi("pos", pos), vi("cos", cos4), vi("sin", sin4)], [out("y")]),
         {"x": x, "pos": pos, "cos": cos4, "sin": sin4})
    cos2, sin2 = rope_caches(8, 4)
    x, pos = f32(1, 2, 3, 8), np.array([[1, 2, 3]], np.int64)
    n = helper.make_node("RotaryEmbedding", ["x", "pos", "cos", "sin"], ["y"], domain="com.microsoft")
    save("rope_4d", model([n], [vi("x", x), vi("pos", pos), vi("cos", cos2), vi("sin", sin2)], [out("y")]),
         {"x": x, "pos": pos, "cos": cos2, "sin": sin2})


@case
def gqa():
    nq, nkv, h = 9, 3, 8
    for name, S, P, scale in [("gqa_prefill", 5, 0, 0.125), ("gqa_decode", 1, 6, 0.125), ("gqa_chunk", 3, 4, 0.125), ("gqa_default_scale", 4, 2, None)]:
        q, k, v = f32(1, S, nq * h), f32(1, S, nkv * h), f32(1, S, nkv * h)
        pk, pv = f32(1, nkv, P, h), f32(1, nkv, P, h)
        seqlens = np.array([P + S - 1], np.int32)
        total = np.array(P + S, np.int32)
        attrs = {"num_heads": nq, "kv_num_heads": nkv}
        if scale is not None:
            attrs["scale"] = scale
        n = helper.make_node("GroupQueryAttention", ["q", "k", "v", "pk", "pv", "seqlens", "total"], ["o", "presk", "presv"],
                             domain="com.microsoft", **attrs)
        feeds = {"q": q, "k": k, "v": v, "pk": pk, "pv": pv, "seqlens": seqlens, "total": total}
        ins = [vi(nm, feeds[nm]) for nm in ["q", "k", "v", "pk", "pv", "seqlens", "total"]]
        save(name, model([n], ins, [out("o"), out("presk"), out("presv")]), feeds)


@case
def gqa_rotary():
    nq, nkv, h = 8, 4, 16
    cos, sin = rope_caches(32, 8)
    for name, S, P in [("gqa_rotary_prefill", 6, 0), ("gqa_rotary_decode", 1, 5)]:
        q, k, v = f32(1, S, nq * h), f32(1, S, nkv * h), f32(1, S, nkv * h)
        pk, pv = f32(1, nkv, P, h), f32(1, nkv, P, h)
        feeds = {"q": q, "k": k, "v": v, "pk": pk, "pv": pv, "seqlens": np.array([P + S - 1], np.int32),
                 "total": np.array(P + S, np.int32), "cos": cos, "sin": sin}
        names = ["q", "k", "v", "pk", "pv", "seqlens", "total", "cos", "sin"]
        n = helper.make_node("GroupQueryAttention", names, ["o", "presk", "presv"], domain="com.microsoft",
                             num_heads=nq, kv_num_heads=nkv, do_rotary=1, rotary_interleaved=0, scale=0.088)
        save(name, model([n], [vi(nm, feeds[nm]) for nm in names], [out("o"), out("presk"), out("presv")]), feeds)


@case
def mha():
    nh, h, S, L = 8, 16, 3, 7
    for name, kshape, scale in [("mha_cross_bnsh", (1, nh, L, h), 0.088), ("mha_cross_3d", (1, L, nh * h), None)]:
        feeds = {"q": f32(1, S, nh * h), "k": f32(*kshape), "v": f32(*kshape)}
        attrs = {"num_heads": nh}
        if scale is not None:
            attrs["scale"] = scale
        n = helper.make_node("MultiHeadAttention", ["q", "k", "v"], ["o"], domain="com.microsoft", **attrs)
        save(name, model([n], [vi(nm, feeds[nm]) for nm in ["q", "k", "v"]], [out("o")]), feeds)


def main():
    os.makedirs(OUT, exist_ok=True)
    inspect_fixture()
    for case in CASES:
        case()


if __name__ == "__main__":
    main()
