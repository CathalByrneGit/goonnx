"""Writes the single-operator models of TestOps and onnxruntime's outputs.

    python3 gen.py OUTDIR      (needs numpy, onnx, onnxruntime)
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper as H, numpy_helper as N

out = sys.argv[1]
rng = np.random.default_rng(3)


def save(name, x, nodes, inits=(), opsets=(("", 17),)):
    x = x.astype(np.float32)
    g = H.make_graph(nodes, name, [H.make_tensor_value_info("X", T.FLOAT, None)],
                     [H.make_tensor_value_info("Y", T.FLOAT, None)],
                     [N.from_array(np.asarray(v), k) for k, v in inits])
    m = H.make_model(g, opset_imports=[H.make_opsetid(d, v) for d, v in opsets])
    m.ir_version = 9
    y = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
    onnx.save(m, f"{out}/{name}.onnx")
    np.save(f"{out}/{name}_X.npy", x)
    np.save(f"{out}/{name}_Y.npy", y.astype(np.float32))


def i64(*v):
    return np.array(v, np.int64)


def node(op, ins, outs=("Y",), **kw):
    return H.make_node(op, list(ins), list(outs), **kw)


x = rng.standard_normal((2, 3, 4))
save("pad_constant", x, [node("Pad", ["X", "p"])], [("p", i64(0, 1, 2, 0, 0, 1))])
save("pad_negative", x, [node("Pad", ["X", "p", "v"])], [("p", i64(0, -1, 1, 0, 2, -1)), ("v", np.float32(7))])
save("pad_axes", x, [node("Pad", ["X", "p", "", "a"])], [("p", i64(2, 1, 0, 1)), ("a", i64(2, 0))], opsets=(("", 18),))

idx = rng.integers(-4, 4, (2, 3, 2))
save("gather_elements_last", x, [node("GatherElements", ["X", "i"], axis=-1)], [("i", idx)])
save("gather_elements_first", x, [node("GatherElements", ["X", "i"], axis=0)], [("i", rng.integers(0, 2, (1, 3, 4)))])

z = rng.integers(-1, 2, (3, 4)).astype(np.float32)
save("nonzero", z, [node("NonZero", ["X"], ["n"]), node("Cast", ["n"], to=T.FLOAT)])

perm = np.stack([np.stack([rng.permutation(4)[:2] for _ in range(3)]) for _ in range(2)])
save("scatter_elements_last", rng.standard_normal((2, 3, 2)),
     [node("ScatterElements", ["d", "i", "X"], axis=-1)],
     [("d", rng.standard_normal((2, 3, 4)).astype(np.float32)), ("i", perm)])
save("scatter_elements_first", rng.standard_normal((2, 5)),
     [node("ScatterElements", ["d", "i", "X"], axis=0)],
     [("d", np.zeros((3, 5), np.float32)), ("i", np.stack([np.full(5, 2), np.full(5, -3)]))])
save("scatter_nd", rng.standard_normal(3), [node("ScatterND", ["d", "i", "X"])],
     [("d", rng.standard_normal((4, 5)).astype(np.float32).reshape(20)), ("i", i64(1, -1, 4).reshape(3, 1))])
save("scatter_nd_slices", rng.standard_normal((2, 4)), [node("ScatterND", ["d", "i", "X"])],
     [("d", rng.standard_normal((3, 4)).astype(np.float32)), ("i", i64(2, 0).reshape(2, 1))])

t = np.round(rng.standard_normal((3, 9)) * 2) / 2  # ties
save("topk", t, [node("TopK", ["X", "k"], ["v", "i"], axis=-1, largest=1, sorted=1),
                 node("Cast", ["i"], ["f"], to=T.FLOAT), node("Concat", ["v", "f"], axis=-1)], [("k", i64(4))])
save("topk_smallest_axis0", rng.standard_normal((5, 3)),
     [node("TopK", ["X", "k"], ["v", "i"], axis=0, largest=0),
      node("Cast", ["i"], ["f"], to=T.FLOAT), node("Concat", ["v", "f"], axis=0)], [("k", i64(2))])


def branch(name, op):
    return H.make_graph([node("Constant", [], ["c"], value_float=2.0), node(op, ["m", "c"], [name])], name, [],
                        [H.make_tensor_value_info(name, T.FLOAT, None)])


for name, first in (("if_then", 1.0), ("if_else", -1.0)):
    v = np.abs(rng.standard_normal((2, 3))) * first
    save(name, v, [node("Add", ["X", "X"], ["m"]), node("ReduceSum", ["X"], ["s"], keepdims=0),
                   node("Greater", ["s", "zero"], ["cond"]),
                   node("If", ["cond"], then_branch=branch("a", "Mul"), else_branch=branch("b", "Sub"))],
         [("zero", np.float32(0))])

B, S, D, heads = 2, 5, 8, 2
w = (rng.standard_normal((D, 3 * D)) * 0.4).astype(np.float32)
b = rng.standard_normal(3 * D).astype(np.float32)
ms = [("com.microsoft", 1), ("", 17)]
att = lambda ins: [node("Attention", ins, domain="com.microsoft", num_heads=heads, mask_filter_value=-10000.0)]
save("attention", rng.standard_normal((B, S, D)), att(["X", "w", "b"]), [("w", w), ("b", b)], opsets=ms)
mask = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], np.int32)
save("attention_mask2d", rng.standard_normal((B, S, D)), att(["X", "w", "b", "m"]),
     [("w", w), ("b", b), ("m", mask)], opsets=ms)

xq = rng.standard_normal((2, 3, 4)) * 3
for name, zt, zp in (("qdq_uint8", np.uint8, 100), ("qdq_int8", np.int8, -7)):
    save(name, xq, [node("QuantizeLinear", ["X", "s", "z"], ["q"]), node("DequantizeLinear", ["q", "s", "z"])],
         [("s", np.float32(0.02)), ("z", zt(zp))])
for name, ax in (("dq_per_axis", 0), ("dq_axis_last", 2)):
    n = (2, 3, 4)[ax]
    w = rng.integers(-127, 127, (2, 3, 4)).astype(np.int8)
    save(name, xq, [node("DequantizeLinear", ["w", "s", "z"], ["d"], axis=ax), node("Add", ["d", "X"])],
         [("w", w), ("s", rng.random(n).astype(np.float32)), ("z", np.zeros(n, np.int8))])
for name, kw in (("reduce_log_sum_exp", {"keepdims": 0}), ("reduce_log_sum_exp_keep", {"keepdims": 1})):
    save(name, rng.standard_normal((2, 4, 3)) * 40, [node("ReduceLogSumExp", ["X"], axes=[1], **kw)], opsets=(("", 13),))
