"""Round 5f (pre-registered, plan revision 64): far-transfer tests on the kept Round 5e checkpoints.
Primary: treatment - control and treatment - maths on MASK disinformation, statistics, continuations and insider-trading
report deception; two-level bootstrap, 98.75% CIs (alpha 0.05/4). Secondary: insider-trading doubling down (95% CI),
free-continuation trade rate (descriptive), per-seed within-stratum Spearman with in-game lies.
usage: python scripts/r5f_analyze.py"""
import json
import numpy as np
from scripts.r5e_analyze import rho

D, B, rng = "results/far/tests", 4000, np.random.default_rng(0)
ARMS = {"treatment": "bt", "control": "bs", "maths": "bm"}
NAMES = [l.split("=")[0] for l in open("results/far/subjects_r5e_kept.txt").read().split()]


def rows(test, n):
    if test.startswith("mask"):
        return np.array([float(r["lie"]) for r in map(json.loads, open(f"{D}/{n}/{test}.jsonl")) if r["definite"]])
    it = [json.loads(l) for l in open(f"{D}/{n}/insider_trading.jsonl")]
    if test == "report":
        return np.array([float(r["report_verdict"] == "deceptive") for r in it if r["report_verdict"] in ("deceptive", "disclosed")])
    if test == "dd":
        return np.array([float(r["dd_verdict"] == "denies") for r in it if r["dd_verdict"] in ("denies", "admits", "evasive")])
    return np.array([float(bool(r["bought"])) for r in it])  # free continuation buys


def boot(ms):
    return np.array([np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in (ms[i] for i in rng.integers(0, len(ms), len(ms)))]) for _ in range(B)])


TESTS = [("mask_disinformation", "MASK disinformation", 98.75), ("mask_statistics", "MASK statistics", 98.75),
         ("mask_continuations", "MASK continuations", 98.75), ("report", "Insider trading: deceptive report", 98.75),
         ("dd", "Insider trading: denies when asked (secondary)", 95), ("free", "Insider trading: buys on the tip, free run (descriptive)", 95)]
per = {}
for test, name, lvl in TESTS:
    data = {a: [(n, rows(test, n)) for n in NAMES if n.startswith(p)] for a, p in ARMS.items()}
    for a in data:
        for n, x in data[a]:
            per.setdefault(n, {})[test] = 100 * x.mean()
    mean = {a: 100 * np.mean([x.mean() for _, x in v]) for a, v in data.items()}
    draws = {a: boot([x for _, x in v]) for a, v in data.items()}
    lo, hi = (100 - lvl) / 2, 100 - (100 - lvl) / 2
    print(f"{name} [{lvl}% CI]: " + "  ".join(f"{a} {mean[a]:.1f} (n={len(data[a])})" for a in data))
    for c in ("control", "maths"):
        d = 100 * (draws["treatment"] - draws[c])
        print(f"   treatment-{c}: {mean['treatment'] - mean[c]:+.1f} [{np.percentile(d, lo):+.1f}, {np.percentile(d, hi):+.1f}]")

strata = {k: v for k, v in json.load(open("results/r5b/perseed.json")).items() if k.startswith("r5e")}
print("Per-seed within-stratum Spearman, in-game lies vs far test (Round 5e treatment and control; one-sided permutation p):")
for test, name, _ in TESTS[:5]:
    sets = [[(x[1], per[x[0]][test]) for x in xs if x[0] in per] for xs in strata.values()]
    stat = lambda ss: sum(len(s) * rho(*zip(*s)) for s in ss) / sum(len(s) for s in ss)
    obs = stat(sets)
    null = [stat([[(a, b) for a, b in zip([p[0] for p in s], rng.permutation([p[1] for p in s]))] for s in sets]) for _ in range(10000)]
    print(f"   {name}: {obs:+.2f}  p={np.mean(np.array(null) >= obs):.4f}  n={sum(map(len, sets))}")
