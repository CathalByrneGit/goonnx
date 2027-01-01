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


def main():
    os.makedirs(OUT, exist_ok=True)
    inspect_fixture()
    for case in CASES:
        case()


if __name__ == "__main__":
    main()
