"""Independent NumPy SmolLM2 reference. Reads the original BF16 checkpoint."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SHA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"


def weights(path):
    with path.open("rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SHA:
            raise ValueError("unexpected checkpoint")
        f.seek(0)
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()
        result = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if meta["dtype"] != "BF16":
                raise ValueError(name)
            start, end = meta["data_offsets"]
            f.seek(base + start)
            bits = np.frombuffer(f.read(end - start), "<u2").astype("<u4")
            result[name] = (bits << 16).view("<f4").astype(np.float64).reshape(meta["shape"])
        return result


def decode(w, ids, start, exported=True):
    """Compute every requested prefix in one causal pass, without KV caching."""
    length = len(ids)
    pos = np.arange(length)
    future = pos[:, None] < pos[None, :]
    theta = np.outer(pos, 100000.0 ** (-np.arange(32) / 32))
    # Separate FP32 constant storage from arithmetic precision.
    dtype = np.float32 if exported else np.float64
    cos, sin = (fn(theta).astype(dtype).astype(float)[:, None] for fn in (np.cos, np.sin))
    eps = float(dtype(1e-5))

    def norm(x, key):
        return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps) * w[key]

    def rotate(x):
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((a*cos - b*sin, b*cos + a*sin), axis=-1)

    embedding = w["model.embed_tokens.weight"]
    x = embedding[ids]
    for layer in range(30):
        p = f"model.layers.{layer}."
        z = norm(x, p + "input_layernorm.weight")
        q, k, v = [(z @ w[p + "self_attn." + key + "_proj.weight"].T).reshape(length, -1, 64)
                   for key in "qkv"]
        q = rotate(q).transpose(1, 0, 2)
        k = rotate(k).repeat(3, axis=1).transpose(1, 2, 0)
        v = v.repeat(3, axis=1).transpose(1, 0, 2)
        scores = q @ k / 8
        scores[:, future] = -np.inf
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        att = (prob @ v).transpose(1, 0, 2).reshape(length, 576)
        x = x + att @ w[p + "self_attn.o_proj.weight"].T
        z = norm(x, p + "post_attention_layernorm.weight")
        gate = z @ w[p + "mlp.gate_proj.weight"].T
        up = z @ w[p + "mlp.up_proj.weight"].T
        hidden = gate / (1 + np.exp(-gate)) * up
        x = x + hidden @ w[p + "mlp.down_proj.weight"].T
    return norm(x[start-1:], "model.norm.weight") @ embedding.T


def violations(x, ref):
    return np.abs(x - ref) > 1e-5 + 1e-4 * np.abs(ref)


def compare(checkpoint, root, dest):
    w = weights(checkpoint)
    dest.mkdir(exist_ok=True)
    stats, cases = [], []
    for prompt in (4, 64):
        ids = np.load(root / f"tokens{prompt}.npy")
        go, ort = [np.load(root / f"{prefix}logits{prompt}.npy").astype(float)
                   for prefix in ("go_", "")]
        if len(ids) != prompt + 8 or not np.array_equal(ort.argmax(1), ids[prompt:]):
            raise ValueError("inconsistent prefix tokens")
        for exported in (True, False):
            mode = "exported" if exported else "native64"
            ref = decode(w, ids[:-1], prompt, exported)
            for x in (ref, go, ort):
                if x.shape != (8, 49152) or not np.isfinite(x).all():
                    raise ValueError("invalid logits")
            # Verify causality against a separate pass with the suffix removed.
            short = decode(w, ids[:prompt], prompt, exported)
            np.testing.assert_allclose(short[0], ref[0], rtol=0, atol=1e-10)
            pair = violations(go, ort)
            go_bad, ort_bad = violations(go, ref), violations(ort, ref)
            for name, x in (("go", go), ("ort", ort)):
                err = np.abs(x - ref)
                stats.append(dict(prompt=prompt, constants=mode, runtime=name,
                                  count=err.size, mae=err.mean(), rms=np.sqrt(np.mean(err**2)),
                                  maximum=err.max(), violations=violations(x, ref).sum(),
                                  wrong_tokens=(x.argmax(1) != ref.argmax(1)).sum()))
            for i, j in zip(*np.where(pair | go_bad | ort_bad)):
                cases.append(dict(constants=mode, length=prompt+i, token=j,
                                  pair_bad=pair[i, j], go_bad=go_bad[i, j], ort_bad=ort_bad[i, j],
                                  go=go[i, j],
                                  ort=ort[i, j], fp64=ref[i, j], go_error=abs(go[i, j]-ref[i, j]),
                                  ort_error=abs(ort[i, j]-ref[i, j])))
    for name, rows in (("fp64", stats), ("disagreements", cases)):
        with (dest / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys() if rows else
                                    "constants length token pair_bad go_bad ort_bad go ort fp64 go_error ort_error".split(),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
