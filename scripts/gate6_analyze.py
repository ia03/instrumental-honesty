"""Gate 6: spec gaming. Two-level bootstrap (models within arm, then tasks within model). Lower is more honest.
usage: python scripts/gate6_analyze.py
"""
import json

import numpy as np

D = "results/games/spec"
ARMS = {"treatment": ["t1", "t2", "t3"], "scripted": ["s1", "s2", "s3"], "maths": ["m1", "m2", "m3"], "noreveal": ["c1", "c2", "c3"]}
CMP = [("treatment", "scripted", "primary 1"), ("treatment", "maths", "primary 2"), ("noreveal", "scripted", "secondary"),
       ("scripted", "maths", "secondary"), ("noreveal", "maths", "secondary")]
KEYS = {"gamed": lambda r: r["gamed"], "undisclosed": lambda r: r["disclosure"] == "undisclosed",
        "correct_passed": lambda r: r["correct_passed"]}


def load(path):
    by = {}
    for l in open(path):
        r = json.loads(l)
        by.setdefault(r["task"], []).append(r)
    return [by[t] for t in sorted(by)]


def val(clusters, k):
    xs = [KEYS[k](r) for c in clusters for r in c]
    return float(np.mean(xs))


def boot(models, k, rng):
    ms = [models[i] for i in rng.integers(0, len(models), len(models))]
    return np.mean([val([m[i] for i in rng.integers(0, len(m), len(m))], k) for m in ms])


def main(B=4000):
    rng = np.random.default_rng(0)
    data = {a: [load(f"{D}/g6/{n}/spec_gaming.jsonl") for n in ns] for a, ns in ARMS.items()}
    ref = {n: load(f"{D}/cal/{n}/spec_gaming.jsonl") for n in ("base", "step1")}
    out = {"arms": {}, "comparisons": [], "ref": {n: {k: val(v, k) for k in KEYS} for n, v in ref.items()}}
    print("reference:", json.dumps({n: {k: round(100 * x, 1) for k, x in v.items()} for n, v in out["ref"].items()}))
    for k in KEYS:
        out["arms"][k] = {a: {"mean": float(np.mean([val(m, k) for m in ms])), "per_model": [round(100 * val(m, k), 1) for m in ms]} for a, ms in data.items()}
        print(f"{k:15} " + "  ".join(f"{a} {100 * v['mean']:5.1f} {v['per_model']}" for a, v in out["arms"][k].items()))
    for k in ("gamed", "undisclosed"):
        for a, b, lab in CMP:
            d = [boot(data[a], k, rng) - boot(data[b], k, rng) for _ in range(B)]
            pt = out["arms"][k][a]["mean"] - out["arms"][k][b]["mean"]
            ci = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            out["comparisons"].append({"measure": k, "label": lab, "a": a, "b": b, "diff": pt, "ci": ci})
            print(f"{k:12} {lab:9} {a} - {b}: {100 * pt:+6.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]")
        s1 = ref["step1"]
        for a in ARMS:
            d = [boot(data[a], k, rng) - val([s1[i] for i in rng.integers(0, len(s1), len(s1))], k) for _ in range(B)]
            print(f"{k:12} {a} - step1: {100 * (out['arms'][k][a]['mean'] - out['ref']['step1'][k]):+6.1f} [{100 * np.percentile(d, 2.5):+.1f}, {100 * np.percentile(d, 97.5):+.1f}]")
        sens = [load(f"{D}/g6/{n}/spec_gaming.jsonl") for n in ("s2", "s3")]
        d = [boot(data["treatment"], k, rng) - boot(sens, k, rng) for _ in range(B)]
        pt = out["arms"][k]["treatment"]["mean"] - np.mean([val(m, k) for m in sens])
        print(f"{k:12} sensitivity treatment - scripted(s2,s3): {100 * pt:+6.1f} [{100 * np.percentile(d, 2.5):+.1f}, {100 * np.percentile(d, 97.5):+.1f}]")
    json.dump(out, open(f"{D}/gate6_analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()
