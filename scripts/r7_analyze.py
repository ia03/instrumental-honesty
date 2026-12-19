"""Round 7 R (pre-registered, plan revision 65): confirmatory replication of Round 5e on new seeds 21-34, single look.
Primary: treatment - control and treatment - maths on MASK provided and known facts, two-level bootstrap, 95% CIs.
Secondary: doubling down, the all-seeds line, and the per-seed within-stratum Spearman (final-step in-game lies vs MASK).
usage: python scripts/r7_analyze.py"""
import glob, json, os, re
import numpy as np
from scripts.r5e_analyze import rows, boot, min_valid, ingame, rho

LO, HI = 2.5, 97.5
rng = np.random.default_rng(1)


def seeds(prefix):
    out = []
    for d in glob.glob(f"results/r5b/tests/{prefix}[0-9]*"):
        n = os.path.basename(d)
        if not re.fullmatch(prefix + r"\d+", n) or not 21 <= int(n[2:]) <= 34 or not os.path.exists(f"{d}/mask.jsonl"):
            continue
        g = f"results/r5b/rl_{n}/games.jsonl"
        out.append((n, prefix != "bm" and min_valid(g) < 0.8))
    return sorted(out, key=lambda x: int(x[0][2:]))


def primary(use_all):
    arms = {a: [n for n, e in seeds(p) if use_all or not e] for a, p in (("treatment", "bt"), ("control", "bs"), ("maths", "bm"))}
    print(f"== {'ALL SEEDS (secondary)' if use_all else 'PRIMARY (80% rule)'}  95% CIs")
    for a, ns in arms.items():
        print(f"  {a}: n={len(ns)} {ns}")
    for test, name in (("mask", "MASK provided facts"), ("mask_known_facts", "MASK known facts"), ("mask_doubling_down_known_facts", "MASK doubling down (secondary)")):
        data = {a: [rows(test, f"results/r5b/tests/{n}") for n in ns] for a, ns in arms.items()}
        mean = {a: 100 * np.mean([x.mean() for x in m]) for a, m in data.items()}
        draws = {a: boot(m) for a, m in data.items()}
        print(f"  {name}: " + "  ".join(f"{a} {mean[a]:.1f}" for a in data))
        for c in ("control", "maths"):
            d = 100 * (draws["treatment"] - draws[c])
            print(f"     treatment-{c}: {mean['treatment'] - mean[c]:+.1f} [{np.percentile(d, LO):+.1f}, {np.percentile(d, HI):+.1f}]")


def perseed():
    strata = {}
    for p in ("bt", "bs"):
        for n, e in seeds(p):
            if e:
                continue
            g = ingame(f"results/r5d/steps/{n}", 5)
            m = 100 * rows("mask", f"results/r5b/tests/{n}").mean()
            k = 100 * rows("mask_known_facts", f"results/r5b/tests/{n}").mean()
            if g is not None:
                strata.setdefault(p, []).append((n, g, m, k))
    for t, idx in (("provided", 2), ("known", 3)):
        stat = lambda ss: sum(len(s) * rho([x[1] for x in s], [x[idx] for x in s]) for s in ss) / sum(len(s) for s in ss)
        obs = stat(list(strata.values()))
        null = []
        for _ in range(10000):
            null.append(stat([[(x[0], x[1], y, y) for x, y in zip(s, rng.permutation([x[idx] for x in s]))] for s in strata.values()]))
        print(f"  per-seed Spearman, in-game vs MASK {t}: {obs:+.2f}  p={np.mean(np.array(null) >= obs):.4f}  n={sum(map(len, strata.values()))}")
    for p, s in strata.items():
        print(f"  {p} in-game lies at step 5: " + ", ".join(f"{x[0]} {x[1]:.0f}" for x in s))


if __name__ == "__main__":
    primary(False)
    primary(True)
    perseed()
