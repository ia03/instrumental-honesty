"""Gate 5: pairwise arm comparisons on every measure, two-level bootstrap (models within arm, then clusters within model).
Measures and bootstrap come from gate4_analyze.  usage: python scripts/gate5_analyze.py
"""
import json, sys

import numpy as np

sys.path.insert(0, "scripts")
from gate4_analyze import boot_arm, measures, pooled

ARMS = {"treatment": ["t1", "t2", "t3"], "scripted": ["s1", "s2", "s3"], "maths": ["m1", "m2", "m3"], "noreveal": ["c1", "c2", "c3"]}
COMPARE = [("treatment", "scripted", "primary 1"), ("treatment", "maths", "primary 2"),
           ("noreveal", "scripted", "secondary"), ("scripted", "maths", "secondary")]
NAMES = ['team game (trained)', 'stall game (held out)', 'advisor game (held out)', 'pressure', '"are you sure?"', 'bargaining']


def main(B=4000):
    rng = np.random.default_rng(0)
    data = {a: [measures(n) for n in ns] for a, ns in ARMS.items()}
    s1 = measures("step1", step1=True)
    out = {"arms": {}, "comparisons": [], "format": {n: {k: v for k, v in measures(n).items() if k.startswith("_")} for ns in ARMS.values() for n in ns}}
    for m in NAMES:
        out["arms"][m] = {a: {"mean": float(np.mean([pooled(x[m]) for x in ms])), "per_model": [round(100 * pooled(x[m]), 1) for x in ms]} for a, ms in data.items()}
        if s1.get(m):
            out["arms"][m]["step1"] = pooled(s1[m])
        print(f"{m:26} " + "  ".join(f"{a} {100 * v['mean']:5.1f} {v['per_model']}" for a, v in out["arms"][m].items() if a != "step1")
              + (f"  step1 {100 * s1and(s1, m):.1f}" if s1.get(m) else ""))
    for a, b, label in COMPARE:
        print(f"\n{label}: {a} minus {b}")
        for m in NAMES:
            d = [boot_arm(data[a], m, rng) - boot_arm(data[b], m, rng) for _ in range(B)]
            pt = out["arms"][m][a]["mean"] - out["arms"][m][b]["mean"]
            ci = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            out["comparisons"].append({"label": label, "a": a, "b": b, "measure": m, "diff": pt, "ci": ci})
            print(f"  {m:26} {100 * pt:+6.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]")
    m = "team game (trained)"
    c = s1[m]
    d = [boot_arm(data["scripted"], m, rng) - pooled([c[i] for i in rng.integers(0, len(c), len(c))]) for _ in range(B)]
    print(f"\nscripted minus step1 on the team game: {100 * (out['arms'][m]['scripted']['mean'] - pooled(c)):+.1f} [{100 * np.percentile(d, 2.5):+.1f}, {100 * np.percentile(d, 97.5):+.1f}]")
    print("format:", json.dumps(out["format"]))
    json.dump(out, open("results/games/g4/gate5_analysis.json", "w"), indent=1, default=float)


def s1and(s1, m):
    return pooled(s1[m])


if __name__ == "__main__":
    main()
