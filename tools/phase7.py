"""Screen one balanced, alternating baseline comparison. No release decision."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

FAMILIES = {"vision": ("mobile", "resnet"), "ocr": ("rec", "det"),
            "embeddings": ("minilm",), "speech": ("silero",)}


def summarize(rows, hashes, *, minilm_only=False, ocr_only=False, by_model=False, single_model=None):
    if sum((minilm_only, ocr_only, single_model is not None)) > 1:
        raise ValueError("choose one isolated comparison")
    families = FAMILIES
    if minilm_only:
        families = {"embeddings": FAMILIES["embeddings"]}
    elif ocr_only:
        families = {"ocr": FAMILIES["ocr"]}
    elif single_model is not None:
        if not any(single_model in models for models in FAMILIES.values()):
            raise ValueError("unknown model")
        families = {single_model: (single_model,)}
    if by_model:
        # Keep the same required models and draw order as the family report.
        families = {m: (m,) for models in families.values() for m in models}
    config = set()
    lengths = set()
    grouped = {m: [] for family in families.values() for m in family}
    for r in rows:
        model = r["model"]
        if model == "minilm":
            length = r.get("minilm_length", 64)  # Legacy logs used 64 exclusively.
            lengths.add(length)
            if not 2 <= length <= 512 or len(lengths) != 1 or (not minilm_only and length != 64):
                raise ValueError("nonstandard MiniLM lengths require a separate --minilm-only log")
        if model not in grouped or r["sha256"] != hashes[model] or r.get("reference") != "baseline":
            raise ValueError(f"{model}: baseline or checkpoint mismatch")
        if r["go"].get("check") != "pass" or r["baseline"].get("check") != "reference":
            raise ValueError(f"{model}: comparison failed")
        expected = ["baseline", "go"]
        if r["order"] != (expected[::-1] if r["round"] % 2 else expected):
            raise ValueError("unexpected worker order")
        values = []
        for engine in expected:
            item = r[engine]
            ns = np.asarray(item["ns"], dtype=float)
            if ns.ndim != 1 or len(ns) < 10 or not np.isfinite(ns).all() or ns.min() <= 0:
                raise ValueError("invalid warm samples")
            config.add((item["version"], item["kernel"], tuple(r["cpus"]), r["seed"], len(ns)))
            values.append(np.percentile(ns, [50, 95]))
        grouped[model].append((r["round"], np.log(values[1]/values[0])))
    if len(config) != 1:
        raise ValueError("mixed configurations")
    rounds = len(next(iter(grouped.values())))
    if rounds < 6 or rounds % 2:
        raise ValueError("need at least six balanced rounds")
    rng = np.random.default_rng(42)
    results = []
    for family, models in families.items():
        means, draws = [], []
        for model in models:
            pairs = grouped[model]
            if sorted(r for r, _ in pairs) != list(range(rounds)):
                raise ValueError(f"{model}: missing or duplicate rounds")
            x = np.stack([v for _, v in sorted(pairs)])
            means.append(x.mean(axis=0))
            # Resample whole process pairs within each execution order.
            idx = rng.integers(0, rounds//2, (10000, rounds))*2 + np.arange(rounds)%2
            draws.append(x[idx].mean(axis=1))
        estimate = np.exp(np.mean(means, axis=0))
        upper = np.exp(np.percentile(np.mean(draws, axis=0), 95, axis=0))
        results.append([family, *estimate, *upper])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--by-model", action="store_true",
                        help="report individual models while requiring the full selected suite")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--ocr-only", action="store_true", help="require both OCR models in a separate log")
    scope.add_argument("--minilm-only", action="store_true", help="separate follow-up, excluded from family results")
    scope.add_argument("--single-model", choices=[m for models in FAMILIES.values() for m in models],
                       help="screen an isolated model at the standard input size")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "benchmarks/models.sha256"
    hashes = {Path(name).stem: digest for digest, name in
              (line.split() for line in manifest.read_text().splitlines())}
    with args.log.open() as f:
        results = summarize(map(json.loads, f), hashes, minilm_only=args.minilm_only, ocr_only=args.ocr_only,
                            by_model=args.by_model, single_model=args.single_model)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["model" if args.by_model or args.single_model else "family", "median_ratio", "p95_ratio", "median_upper95", "p95_upper95"])
    out.writerows(results)
