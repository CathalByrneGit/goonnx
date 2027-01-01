"""Compare carried Microsoft Attention caches with ONNX Runtime and full prefill."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import onnxruntime as rt


def model(path, weights, bias, cached):
    inputs = [h.make_tensor_value_info("x", T.FLOAT, [2, "S", 32]),
              h.make_tensor_value_info("mask", T.INT32, [2, "T"])]
    names = ["x", "w", "b", "mask"]
    if cached:
        inputs.append(h.make_tensor_value_info("past", T.FLOAT, [2, 2, 4, "P", 8]))
        names.append("past")
    outputs = [h.make_tensor_value_info("y", T.FLOAT, [2, "S", 32]),
               h.make_tensor_value_info("present", T.FLOAT, [2, 2, 4, "T", 8])]
    node = h.make_node("Attention", names, ["y", "present"], domain="com.microsoft",
                       num_heads=4, unidirectional=1, scale=0.25)
    graph = h.make_graph([node], "kv", inputs, outputs,
                         [nh.from_array(weights, "w"), nh.from_array(bias, "b")])
    onnx.save(h.make_model(graph, ir_version=9, opset_imports=[
        h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)]), path)
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    return rt.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def check(worker, root):
    rng = np.random.default_rng(42)
    x, w, b = [rng.normal(0, .2, shape).astype("float32")
               for shape in [(2, 13, 32), (32, 96), (96,)]]
    paths = [root / "start.onnx", root / "step.onnx"]
    sessions = [model(path, w, b, i) for i, path in enumerate(paths)]
    fixed = onnx.load(paths[1])
    node = fixed.graph.node[0]
    node.input.extend(["", "length"])
    node.attribute.append(h.make_attribute("past_present_share_buffer", 1))
    fixed.graph.input.append(h.make_tensor_value_info("length", T.INT32, [1]))
    for info in (fixed.graph.input[2], fixed.graph.output[1]):
        info.type.tensor_type.shape.dim[3].dim_value = 16
    fixed_path = root / "fixed.onnx"
    onnx.save(fixed, fixed_path)
    buffer = np.zeros((2, 2, 4, 16, 8), dtype="float32")
    mask = np.ones((2, 13), dtype="int32")
    mask[1, 2] = 0
    full = sessions[0].run(None, {"x": x, "mask": mask})
    start = 0
    for end in (5, 6, 9, 12, 13):
        feeds = {"x": x[:, start:end], "mask": mask[:, :end]}
        cached = int(start > 0)
        if cached:
            feeds["past"] = ref[1]
        ref = sessions[cached].run(None, feeds)
        if cached:
            feeds["past"] = got[1]
        for i, value in enumerate(feeds.values()):
            np.save(root / f"in{i}.npy", np.ascontiguousarray(value))
        for output in root.glob("go*.npy"):
            output.unlink()
        subprocess.run([worker, "-runs", "1", paths[cached], root],
                       stdout=subprocess.DEVNULL, check=True)
        got = [np.load(root / f"go{i}.npy") for i in range(2)]
        for actual, expected, whole in zip(got, ref, (full[0][:, start:end], full[1][:, :, :, :end])):
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(actual, whole, rtol=1e-4, atol=1e-5)
        print(start, end, *(np.max(np.abs(a-b)) for a, b in zip(got, ref)))
        # Compare the fixed-capacity Go export with the equivalent
        # growing ORT cache. Only the live prefix has defined values.
        np.save(root / "in2.npy", buffer)
        np.save(root / "in3.npy", np.array([start], dtype="int32"))
        for output in root.glob("go*.npy"):
            output.unlink()
        subprocess.run([worker, "-reuse-kv", "-runs", "1", fixed_path, root],
                       stdout=subprocess.DEVNULL, check=True)
        buffer = np.load(root / "go1.npy")
        assert buffer.shape == (2, 2, 4, 16, 8)
        np.testing.assert_allclose(np.load(root / "go0.npy"), ref[0], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(buffer[:, :, :, :end], ref[1], rtol=1e-4, atol=1e-5)
        start = end


if __name__ == "__main__":
    rt.disable_telemetry_events()
    with tempfile.TemporaryDirectory() as work:
        check(Path(sys.argv[1]).resolve(), Path(work))
