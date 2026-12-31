"""Write ORT residual checkpoints for TestSmolReplay without changing the model on disk."""
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
import onnxruntime as rt


def trace(root):
    model = onnx.load(root / "full.onnx", load_external_data=False)
    # Capture both residual additions per block and the input to the tied head.
    producers = {name: n.op_type for n in model.graph.node for name in n.output}
    names = [n.output[0] for n in model.graph.node if n.op_type == "Add"
             and any(producers.get(x) == "MatMul" for x in n.input)]
    if len(names) != 60:
        raise ValueError("expected two residuals per layer")
    # Inspect the attention block and five MLPs that exceeded tolerance
    # when each received the reference residual stream.
    widths = {name: 576 for name in names}
    for i, node in enumerate(model.graph.node):
        if node.op_type == "Attention" and node.output[0] == "att17":
            widths.update(zip(node.input[:3], (576, 192, 192)))
            widths[node.output[0]] = 576
            widths[model.graph.node[i+2].output[0]] = 576
        if node.op_type == "Transpose" and node.input[0].endswith("mlp.gate_proj.weight"):
            layer = int(node.input[0].split(".")[2])
            if layer in (20, 24, 27, 28, 29):
                for offset, width in [(-1, 576), (1, 1536), (3, 1536), (4, 1536),
                                      (5, 1536), (6, 1536), (8, 576)]:
                    widths[model.graph.node[i+offset].output[0]] = width
    names = [n.output[0] for n in model.graph.node if n.output[0] in widths]
    for name in names:
        model.graph.output.append(h.make_tensor_value_info(name, T.FLOAT, [1, "S", widths[name]]))
    last = model.graph.node[-1].input[0]
    model.graph.output.append(h.make_tensor_value_info(last, T.FLOAT, [1, 1, 576]))
    path = root / "residuals.onnx"
    onnx.save(model, path)
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    session = rt.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    tokens = np.load(root / "tokens4.npy")
    expected = np.load(root / "logits4.npy")
    # Vary just the reference runtime's optimizer, using the unmodified graph.
    opts.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    control = rt.InferenceSession(str(root / "full.onnx"), opts, providers=["CPUExecutionProvider"])
    print("length,violations,max_abs,same_token")
    for step, ref in enumerate(expected):
        length = 4 + step
        feeds = {"ids": tokens[None, :length], "pos": np.arange(length, dtype=np.int64)[None]}
        results = session.run(None, feeds)
        y = control.run(None, feeds)[0].ravel()
        delta = np.abs(y.astype(float) - ref)
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite control logits")
        bad = np.count_nonzero(delta > 1e-5 + 1e-4 * np.abs(ref.astype(float)))
        print(length, bad, delta.max(), y.argmax() == ref.argmax(), sep=",")
        np.testing.assert_array_equal(results[0].reshape(-1), ref)
        np.save(root / f"deep{length}.npy", np.concatenate([x.ravel() for x in results[1:]]))
    (root / "deep_names.txt").write_text("\n".join(names + [last]) + "\n")


if __name__ == "__main__":
    trace(Path(sys.argv[1]))
