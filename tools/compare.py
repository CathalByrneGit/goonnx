"""Linux CPU comparison. See COMPETITIVE.md for setup and interpretation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

import numpy as np


def peak():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("missing Linux memory counters")


def worker(engine, model, directory, runs, workers):
    values = [np.load(p) for p in sorted(directory.glob("in*.npy"))]
    if engine == "ort":
        import onnxruntime as ort
        ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = workers
        opts.inter_op_num_threads = 1
        before = peak()
        start = clock()
        session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        load = clock() - start
        args = dict(zip([i.name for i in session.get_inputs()], values, strict=True))
        version = ort.__version__

        def run():
            return session.run(None, args)
    else:
        import openvino as ov
        version = ov.__version__
        before = peak()
        start = clock()
        core = ov.Core()
        compiled = core.compile_model(str(model), "CPU", {
            "INFERENCE_NUM_THREADS": workers, "NUM_STREAMS": 1,
            "INFERENCE_PRECISION_HINT": "f32", "ENABLE_CPU_PINNING": False,
        })
        request = compiled.create_infer_request()
        load = clock() - start

        def run():
            return list(request.infer(values, share_inputs=True, share_outputs=False).values())

    start = clock()
    result = run()
    first = clock() - start
    for _ in range(3):
        result = run()
    times = []
    for _ in range(runs):
        start = clock()
        result = run()
        times.append(clock() - start)
    high = peak()
    for i, value in enumerate(result):
        np.save(directory / f"{engine}{i}.npy", value)
    print(json.dumps(dict(version=version, load_ns=load, first_ns=first,
                          before_kib=before, peak_kib=high, ns=times)))


def inputs(root, name, seed=42, minilm_length=64):
    rng = np.random.default_rng(seed)
    if name in ("mobile", "resnet", "rec", "det"):
        h, w = {"mobile": (224, 224), "resnet": (224, 224),
                "rec": (48, 320), "det": (320, 320)}[name]
        return [rng.uniform(-1, 1, (1, 3, h, w)).astype("float32")]
    if name == "minilm":
        if not 2 <= minilm_length <= 512:
            raise ValueError("MiniLM length must include both boundary tokens and fit 512 positions")
        ids = rng.integers(1000, 20000, (1, minilm_length), dtype="int64")
        ids[0, [0, -1]] = [101, 102]
        return [ids, np.ones_like(ids), np.zeros_like(ids)]
    if name == "silero":
        return [rng.uniform(-.1, .1, (1, 576)).astype("float32"),
                np.zeros((2, 1, 128), "float32"), np.array(16000, "int64")]
    return [np.load(root / f"{name}.npy")]


def compare_outputs(directory, engine, reference="ort"):
    ref = sorted(directory.glob(f"{reference}*.npy"))
    got = sorted(directory.glob(f"{engine}*.npy"))
    if not ref:
        return "no reference", None
    if len(ref) != len(got):
        return "output count", None
    worst = 0.
    ok = True
    for a, b in zip(ref, got):
        x, y = np.load(a), np.load(b)
        if x.shape != y.shape:
            return "shape mismatch", None
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return "nonfinite", None
        worst = max(worst, float(np.max(np.abs(x.astype(float) - y), initial=0)))
        if np.issubdtype(x.dtype, np.integer):
            ok &= np.array_equal(x, y)
        else:
            ok &= np.allclose(y, x, rtol=1e-4, atol=1e-5)
    return ("pass" if ok else "mismatch"), worst


def measure(binary, model, directory, engine, runs, workers):
    if engine == "go":
        command = [binary, "-workers", str(workers), "-runs", str(runs), model, directory]
    else:
        command = [sys.executable, __file__, "--worker", engine, model, directory,
                   str(runs), str(workers)]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if proc.returncode:
            lines = [s for s in proc.stderr.splitlines() if s and "telemetry" not in s]
            return {"error": next((s for s in lines if s.startswith("panic:")),
                                  " ".join(lines[-5:]))[:500]}
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, ValueError, IndexError) as err:
        return {"error": str(err)[:300]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--seed", type=int, default=42, help="seed for synthetic network inputs")
    parser.add_argument("--minilm-length", type=int, default=64,
                        help="MiniLM sequence length, including CLS and SEP (default 64)")
    parser.add_argument("--baseline", type=Path, help="compare a second Go worker in the same round")
    parser.add_argument("--go-only", action="store_true",
                        help="alternate two Go workers and check outputs against --baseline")
    args = parser.parse_args()
    if not 2 <= args.minilm_length <= 512:
        parser.error("--minilm-length must be between 2 and 512")
    if args.go_only and not args.baseline:
        parser.error("--go-only requires --baseline")
    cpus = sorted(os.sched_getaffinity(0))[:args.workers]
    if not 1 <= args.workers == len(cpus) or args.rounds < 1 or (args.runs is not None and args.runs < 1):
        parser.error("invalid worker, round or iteration count")
    os.sched_setaffinity(0, cpus)
    os.environ.update(GOMAXPROCS=str(args.workers), OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS=str(args.workers), OPENVINO_TELEMETRY_DISABLED="1")
    engines = ["go"] if args.go_only else ["ort", "go", "ov"]
    if args.baseline:
        engines.insert(0, "baseline")
    with args.output.open("x") as log:
        for name in args.models:
            model = args.root / f"{name}.onnx"
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            feeds = inputs(args.root, name, args.seed, args.minilm_length)
            runs = args.runs or (100 if name.startswith(("MatMul", "QLinear", "ConvI")) else 15)
            for r in range(args.rounds):
                with tempfile.TemporaryDirectory() as temp:
                    directory = Path(temp)
                    for i, x in enumerate(feeds):
                        np.save(directory / f"in{i}.npy", x)
                    offset = r % len(engines)
                    order = engines[offset:] + engines[:offset]
                    row = dict(model=name, sha256=digest, cpus=cpus, round=r, order=order, seed=args.seed)
                    if name == "minilm":
                        row["minilm_length"] = args.minilm_length
                    if args.go_only:
                        row["reference"] = "baseline"
                    for engine in order:
                        if engine == "baseline":
                            # Isolate output names even if one of the workers fails.
                            with tempfile.TemporaryDirectory() as work:
                                for i, x in enumerate(feeds):
                                    np.save(Path(work) / f"in{i}.npy", x)
                                row[engine] = measure(args.baseline.resolve(), model, Path(work),
                                                      "go", runs, args.workers)
                                for output in Path(work).glob("go*.npy"):
                                    output.rename(directory / ("baseline" + output.name[2:]))
                        else:
                            row[engine] = measure(args.binary.resolve(), model, directory,
                                                  engine, runs, args.workers)
                    for engine in engines:
                        data = row[engine]
                        if "error" in data:
                            continue
                        if args.go_only and engine == "baseline":
                            data["check"], data["max_error"] = "reference", None
                        else:
                            data["check"], data["max_error"] = compare_outputs(
                                directory, engine, row.get("reference", "ort"))
                        data["median_us"], data["p95_us"] = (
                            np.percentile(data["ns"], [50, 95]) / 1000).tolist()
                        data["runs_per_second"] = 1e9 / np.mean(data["ns"])
                    print(json.dumps(row), file=log, flush=True)
                    print(name, r, [(e, row[e].get("check", "error"),
                                     round(row[e].get("median_us", 0))) for e in engines],
                          flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), *map(int, sys.argv[5:]))
    else:
        main()
