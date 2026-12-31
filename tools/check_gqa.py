"""Compare FP32 ONNX Attention against ORT and explicit KV repetition."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
import onnxruntime as rt


def case(worker, folder, heads, flat, prefix, mask_kind, version):
    rng = np.random.default_rng(42 + prefix + heads)
    batch, queries, seq, dim = 2, 8, 5, 16

    def rand(*shape):
        return rng.normal(0, .35, shape).astype("float32")

    def layout(x):
        if not flat:
            return x
        return x.transpose(0, 2, 1, 3).reshape(batch, seq, -1)

    q = rand(batch, queries, seq, dim)
    k, v = (rand(batch, heads, seq, dim) for _ in range(2))
    pk, pv = (rand(batch, heads, prefix, dim) for _ in range(2))
    keys = np.concatenate((pk, k), axis=2)
    values = np.concatenate((pv, v), axis=2)
    total = seq + prefix
    scores = q.astype(float) @ np.repeat(keys, queries // heads, axis=1).swapaxes(-1, -2)
    scores *= .25
    feeds = dict(q=layout(q), k=layout(k), v=layout(v))
    names = list(feeds)
    if mask_kind == "causal":
        scores[:, :, np.arange(total)[None, :] > prefix + np.arange(seq)[:, None]] = -np.inf
        names.append("")
    else:
        mask = rand(batch, 1, seq, total)
        if mask_kind == "bool":
            mask = mask > 0
            mask[..., 0] = True
            scores = np.where(mask, scores, -np.inf)
        else:
            scores += mask
        feeds["mask"] = mask
        names.append("mask")
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    expected = [layout(probs @ np.repeat(values, queries // heads, axis=1)), keys, values]
    if prefix:
        feeds.update(pk=pk, pv=pv)
        names.extend(["pk", "pv"])
    attrs = {"q_num_heads": queries, "kv_num_heads": heads} if flat else {}
    output_names = ["y", "present_k", "present_v"]
    node = h.make_node("Attention", names, output_names, is_causal=int(mask_kind == "causal"), **attrs)
    inputs = [h.make_tensor_value_info(name, T.BOOL if a.dtype == bool else T.FLOAT, a.shape)
              for name, a in feeds.items()]
    outputs = [h.make_tensor_value_info(name, T.FLOAT, a.shape)
               for name, a in zip(output_names, expected)]
    model = h.make_model(h.make_graph([node], "gqa", inputs, outputs), ir_version=10,
                         opset_imports=[h.make_opsetid("", version)])
    onnx.checker.check_model(model)
    path = folder / "test.onnx"
    onnx.save(model, path)
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    ref = rt.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]).run(None, feeds)
    for i, x in enumerate(feeds.values()):
        np.save(folder / f"in{i}.npy", np.ascontiguousarray(x))
    subprocess.run([worker, "-runs", "1", path, folder], stdout=subprocess.DEVNULL, check=True)
    got = [np.load(folder / f"go{i}.npy") for i in range(3)]
    for i in range(3):
        for target in (ref[i], expected[i]):
            np.testing.assert_allclose(got[i], target, atol=1e-5, rtol=1e-4, equal_nan=False)
    print(version, heads, 3 if flat else 4, prefix, mask_kind,
          np.max(np.abs(got[0]-ref[0])), np.max(np.abs(got[0]-expected[0])), flush=True)


if __name__ == "__main__":
    rt.disable_telemetry_events()
    for heads in (1, 2, 4, 8):
        for flat in (False, True):
            for prefix, mask, version in [(0, "causal", 23), (7, "causal", 24),
                                          (0, "bool", 24), (0, "float", 23)]:
                with tempfile.TemporaryDirectory() as work:
                    case(Path(sys.argv[1]).resolve(), Path(work), heads, flat, prefix, mask, version)
