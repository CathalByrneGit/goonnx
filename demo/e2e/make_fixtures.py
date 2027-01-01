"""Makes the browser tests' fixtures. Needs onnx, numpy and Pillow.

    python3 demo/e2e/make_fixtures.py

The outputs are committed, so this only needs running to change them.
"""
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "fixtures")
repo = os.path.dirname(os.path.dirname(here))
os.makedirs(out, exist_ok=True)

# A model with an operator goonnx doesn't have: every MaxPool renamed.
mnist = open(os.path.join(repo, "demo/models/mnist.onnx"), "rb").read()
open(os.path.join(out, "unsupported.onnx"), "wb").write(mnist.replace(b"MaxPool", b"MaxPoox"))

# A damaged model: the first half of the file.
open(os.path.join(out, "cut-off.onnx"), "wb").write(mnist[: len(mnist) // 2])

# A PNG with the wrong extension.
Image.new("RGB", (8, 8), "white").save(os.path.join(out, "picture.onnx"), format="PNG")

# A model whose names and metadata contain HTML.
evil = '<img src=x onerror="window.__pwned=1"><b>bold</b>'
x = helper.make_tensor_value_info(evil, TensorProto.FLOAT, [1, 4])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
g = helper.make_graph([helper.make_node("Relu", [evil], ["y"])], evil, [x], [y])
m = helper.make_model(g, producer_name=evil, opset_imports=[helper.make_opsetid("", 13)])
m.ir_version = 8
helper.set_model_props(m, {evil: evil})
onnx.save(m, os.path.join(out, "html.onnx"))

# A slow model: six multiplications by one 256x256 matrix on an input of
# any height, for testing Stop with a large input.
rng = np.random.default_rng(1)
w = numpy_helper.from_array((rng.standard_normal((256, 256)) / 16).astype(np.float32), "w")
nodes, prev = [], "x"
for i in range(6):
    nodes.append(helper.make_node("MatMul", [prev, "w"], [f"h{i}"]))
    prev = f"h{i}"
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["rows", 256])
y = helper.make_tensor_value_info(prev, TensorProto.FLOAT, ["rows", 256])
m = helper.make_model(helper.make_graph(nodes, "slow", [x], [y], [w]), producer_name="goonnx tests",
                      opset_imports=[helper.make_opsetid("", 13)])
m.ir_version = 8
onnx.save(m, os.path.join(out, "slow.onnx"))

# A model whose output is 16 copies of its input, for running out of memory.
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["rows", 256])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["rows16", 256])
reps = numpy_helper.from_array(np.array([16, 1], dtype=np.int64), "repeats")
m = helper.make_model(helper.make_graph([helper.make_node("Tile", ["x", "repeats"], ["y"])], "huge", [x], [y], [reps]),
                      producer_name="goonnx tests", opset_imports=[helper.make_opsetid("", 13)])
m.ir_version = 8
onnx.save(m, os.path.join(out, "huge.onnx"))

# A sideways photo: the hello line, stored turned a quarter left, with an
# EXIF orientation tag (6) saying to turn it a quarter right.
hello = Image.open(os.path.join(repo, "demo/session/testdata/hello.png")).convert("RGB")
hello = hello.resize((hello.width * 2, hello.height * 2), Image.LANCZOS)
stored = hello.transpose(Image.Transpose.ROTATE_90)
exif = Image.Exif()
exif[0x0112] = 6
stored.save(os.path.join(out, "sideways.jpg"), quality=95, exif=exif)
print("fixtures written to", out)
