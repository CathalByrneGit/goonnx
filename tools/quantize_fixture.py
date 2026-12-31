"""Generate a test-only INT4 export from MiniLM's constant FP32 MatMul weights."""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper


def convert(model):
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    converted = set()
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in weights:
            continue
        name = node.input[1]
        w = numpy_helper.to_array(weights[name])
        if w.dtype != np.float32 or w.ndim != 2 or w.shape[0] % 32:
            continue
        k, n = w.shape
        data, scales = name + ".int4", name + ".scales"
        if name not in converted:
            blocks = w.T.reshape(n, -1, 32)
            scale = np.max(np.abs(blocks), axis=2) / np.float32(7)
            scale[scale == 0] = 1
            q = (np.rint(blocks / scale[..., None]) + 8).astype(np.uint8)
            packed = q[..., ::2] | (q[..., 1::2] << 4)
            graph.initializer.extend([numpy_helper.from_array(packed, data),
                                      numpy_helper.from_array(scale.ravel(), scales)])
            converted.add(name)
        node.CopyFrom(helper.make_node("MatMulNBits", [node.input[0], data, scales],
                                       list(node.output), name=node.name, domain="com.microsoft",
                                       K=k, N=n, block_size=32, bits=4))
    if not converted:
        raise ValueError("no eligible MiniLM projections")
    live = {x for node in graph.node for x in node.input} | {x.name for x in graph.output}
    for name in converted - live:
        graph.initializer.remove(weights[name])
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    print(len(converted), "quantized matrices")


if __name__ == "__main__":
    model = onnx.load(sys.argv[1])
    convert(model)
    onnx.save(model, sys.argv[2])
