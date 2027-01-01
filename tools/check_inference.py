"""Generate deterministic test models and check the CLI against ONNX Runtime.

Usage: python tools/check_inference.py ./goonnx NEW_DIRECTORY
Requires numpy, onnx and onnxruntime. Files are kept for benchmarking.
"""

from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnxruntime as ort


binary = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2])
root.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(42)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1


def check(op, x, args, dtype, shape, domain="", **attrs):
    weights = [nh.from_array(value, f"w{i}") for i, value in enumerate(args)]
    node = h.make_node(op, ["x"] + [w.name for w in weights], ["y"],
                       domain=domain, **attrs)
    inp = h.make_tensor_value_info("x", h.np_dtype_to_tensor_dtype(x.dtype), x.shape)
    out = h.make_tensor_value_info("y", dtype, shape)
    graph = h.make_graph([node], op, [inp], [out], weights)
    imports = [h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)]
    model = h.make_model(graph, ir_version=10, opset_imports=imports)
    path = root / f"{op}.onnx"
    feed = root / f"{op}.npy"
    onnx.save(model, path)
    np.save(feed, x)
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    want = session.run(None, {"x": x})[0]
    dest = root / op
    subprocess.run([binary, "run", path, "-i", feed, "-o", dest], check=True,
                   stdout=subprocess.DEVNULL)
    got = np.load(dest / "y.npy")
    if np.issubdtype(want.dtype, np.integer):
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    print(op, got.shape, "max error", np.abs(want.astype(float) - got).max())


def unsigned(*shape):
    return rng.integers(0, 256, shape, dtype="uint8")


def signed(*shape):
    return rng.integers(-128, 128, shape, dtype="int8")


def floats(*shape):
    return rng.standard_normal(shape).astype("float32") * 0.05


def scale(value):
    return np.array(value, dtype="float32")


x, w = unsigned(4, 257), signed(257, 16)
check("MatMulInteger", x, [w, unsigned(), signed()], T.INT32, [4, 16])
check("QLinearMatMul", x, [scale(.01), unsigned(), w, scale(.02), signed(),
                           scale(.43), unsigned()], T.UINT8, [4, 16])
check("QLinearConv", unsigned(1, 8, 7, 9),
      [scale(.02), unsigned(), signed(4, 8, 3, 3), scale(.01),
       np.array(0, dtype="int8"), scale(.23), unsigned(), np.arange(4, dtype="int32")],
      T.UINT8, [1, 4, 7, 9], pads=[1, 1, 1, 1])
check("ConvInteger", unsigned(1, 8, 7, 9), [unsigned(4, 8, 3, 3), unsigned(), unsigned()],
      T.INT32, [1, 4, 7, 9], pads=[1, 1, 1, 1])
check("MatMulNBits", floats(3, 43), [unsigned(32, 3, 8), floats(96), unsigned(64)],
      T.FLOAT, [3, 32], K=43, N=32, block_size=16, bits=4, domain="com.microsoft")
check("Attention", floats(1, 128, 256), [floats(256, 768), floats(768)],
      T.FLOAT, [1, 128, 256], domain="com.microsoft", num_heads=4)
check("Conv", floats(1, 64, 64, 64), [floats(96, 64, 3, 3), floats(96)],
      T.FLOAT, [1, 96, 64, 64], pads=[1, 1, 1, 1])
check("MatMul", floats(1, 768), [floats(768, 768)], T.FLOAT, [1, 768])
check("LSTM", floats(64, 1, 256),
      [floats(1, 1024, 256), floats(1, 1024, 256), floats(1, 2048)],
      T.FLOAT, [64, 1, 1, 256], hidden_size=256)
