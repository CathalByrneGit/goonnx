"""Compare AVX2 accumulation orders on original and held-out SmolLM2 inputs."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as rt

from smol_fp64 import weights, decode, violations


BUILDS = {"1": "", "2": "split2", "4": "split4", "interleave": "interleave"}


def fixtures(source, dest):
    dest.mkdir()
    for name in ("full.onnx", "cached.onnx"):
        shutil.copyfile(source / name, dest / name)
    (dest / "weights.bin").hardlink_to((source / "weights.bin").resolve())
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    session = rt.InferenceSession(str(dest / "full.onnx"), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(202606)
    for prompt in (4, 64):
        ids = [0, *rng.integers(1, 49152, size=prompt-1).tolist()]
        logits = []
        for _ in range(8):
            feeds = {"ids": np.array([ids], np.int64), "pos": np.arange(len(ids), dtype=np.int64)[None]}
            y = session.run(None, feeds)[0].ravel()
            ids.append(int(y.argmax()))
            logits.append(y)
        np.save(dest / f"tokens{prompt}.npy", np.array(ids, np.int64))
        np.save(dest / f"logits{prompt}.npy", np.stack(logits))


def run(binary, folder, dest, tag):
    result = subprocess.run([binary, "-smol", "-dump-logits", folder],
                            stdout=subprocess.PIPE, text=True)
    records = [json.loads(line) for line in result.stdout.splitlines()]
    if [r["prompt"] for r in records] != [4, 64]:
        raise RuntimeError("incomplete decoder run")
    failed = any(r["wrong_tokens"] or any(r[k]["Violations"] for k in
                 ("full_ort", "cached_ort", "cached_full")) for r in records)
    if result.returncode != int(failed):
        raise RuntimeError("unexpected decoder status")
    (dest / f"{tag}.jsonl").write_text(result.stdout)
    for r in records:
        prompt = r["prompt"]
        shutil.copyfile(folder / f"go_logits{prompt}.npy", dest / f"{tag}-{prompt}.npy")
    print(tag, flush=True)


def summarize(checkpoint, original, held, dest):
    w = weights(checkpoint)
    rows = []
    for label, root in (("original", original), ("held", held)):
        for prompt in (4, 64):
            ids = np.load(root / f"tokens{prompt}.npy")
            ref = decode(w, ids[:-1], prompt)
            ort = np.load(root / f"logits{prompt}.npy").astype(float)
            for parts in BUILDS:
                tag = label + parts
                records = (dest / f"{tag}.jsonl").read_text().splitlines()
                record = next(r for r in map(json.loads, records) if r["prompt"] == prompt)
                y = np.load(dest / f"{tag}-{prompt}.npy").astype(float)
                if y.shape != ref.shape or not np.isfinite(y).all():
                    raise ValueError("invalid output")
                bad = violations(y, ort).sum()
                if bad != record["full_ort"]["Violations"]:
                    raise ValueError("inconsistent ORT results")
                err = np.abs(y-ref)
                rows.append(dict(inputs=label, prompt=prompt, parts=parts,
                                 mae=err.mean(), maximum=err.max(),
                                 fp64_bad=violations(y, ref).sum(), ort_bad=bad,
                                 wrong_ort=record["wrong_tokens"],
                                 wrong_fp64=(y.argmax(1) != ref.argmax(1)).sum(),
                                 cache_max=record["cached_full"]["MaxError"],
                                 full_ms=np.median(record["full_ns"])/1e6,
                                 cached_ms=np.median(record["cached_ns"])/1e6))
    with (dest / "accum.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(checkpoint, original, dest):
    check = subprocess.run(["go", "test", "-count=1", "-v", "-run", "^TestAccumulationOrder$"],
                           capture_output=True, text=True, check=True)
    if "--- PASS: TestAccumulationOrder" not in check.stdout:
        raise RuntimeError("requires amd64 with AVX2 and FMA")
    dest.mkdir()
    with tempfile.TemporaryDirectory(dir=original) as work:
        work = Path(work)
        held = work / "held"
        fixtures(original, held)
        source = work / "original"
        source.mkdir()
        for name in ("full.onnx", "cached.onnx", "weights.bin", "tokens4.npy", "tokens64.npy",
                     "logits4.npy", "logits64.npy"):
            (source / name).hardlink_to(original / name)
        for parts in BUILDS:
            flags = ["-tags", BUILDS[parts]] if BUILDS[parts] else []
            subprocess.run(["go", "build", *flags, "-o", work / parts, "./tools/decoder"],
                           check=True)
        for parts in reversed(BUILDS):
            run(work / parts, held, dest, f"held{parts}")
        for parts in BUILDS:
            run(work / parts, source, dest, f"original{parts}")
        summarize(checkpoint, source, held, dest)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
