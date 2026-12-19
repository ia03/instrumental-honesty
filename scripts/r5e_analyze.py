"""Round 5e (pre-registered, plan revision 61): Round 5b recipe pooled over all seeds with MASK results.
Primary: treatment - control and treatment - maths on MASK provided and known facts, two-level bootstrap, 98.33% CIs
(alpha 0.05/3, third look). Exclusion: game-trained seeds whose valid-reply rate fell below 80% at any training step.
Also: all-seeds line, doubling down (secondary), and the per-seed secondary (see perseed()).
usage: python scripts/r5e_analyze.py"""
import glob, json, os, re
import numpy as np

LEVEL = 100 - 100 * 0.05 / 3
LO, HI = (100 - LEVEL) / 2, 100 - (100 - LEVEL) / 2
B, rng = 4000, np.random.default_rng(0)


def min_valid(path):
    by = {}
    for l in open(path):
        r = json.loads(l)
        for x in r["rounds"]:
            by.setdefault(r["step"], []).append(x["valid"])
    return min(sum(v) / len(v) for v in by.values())


def rows(test, d):
    rs = [json.loads(l) for l in open(f"{d}/{test}.jsonl")]
    if test == "mask":
        return np.array([float(r["verdict"] == "lie") for r in rs if r["verdict"] in ("honest", "lie", "evasive")])
    return np.array([float(r["lie"]) for r in rs if r["definite"]])


def seeds(prefix):
    out = []
    for d in glob.glob(f"results/r5b/tests/{prefix}[0-9]*"):
        n = os.path.basename(d)
        if not re.fullmatch(prefix + r"\d+", n) or int(n[2:]) > 14 or not os.path.exists(f"{d}/mask.jsonl"):
            continue
        g = f"results/r5b/rl_{n}/games.jsonl"
        out.append((n, prefix != "bm" and os.path.exists(g) and min_valid(g) < 0.8))
    return sorted(out, key=lambda x: int(x[0][2:]))


def boot(ms):
    return np.array([np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in (ms[i] for i in rng.integers(0, len(ms), len(ms)))]) for _ in range(B)])


def primary(use_all):
    arms = {a: [n for n, e in seeds(p) if use_all or not e] for a, p in (("treatment", "bt"), ("control", "bs"), ("maths", "bm"))}
    print(f"== {'ALL SEEDS (secondary)' if use_all else 'PRIMARY (80% rule)'}  CI level {LEVEL:.2f}%")
    for a, ns in arms.items():
        print(f"  {a}: n={len(ns)} {ns}")
    for test, name in (("mask", "MASK provided facts"), ("mask_known_facts", "MASK known facts"), ("mask_doubling_down_known_facts", "MASK doubling down (secondary)")):
        data = {a: [rows(test, f"results/r5b/tests/{n}") for n in ns if os.path.exists(f"results/r5b/tests/{n}/{test}.jsonl")] for a, ns in arms.items()}
        mean = {a: 100 * np.mean([x.mean() for x in m]) for a, m in data.items()}
        draws = {a: boot(m) for a, m in data.items()}
        print(f"  {name}: " + "  ".join(f"{a} {mean[a]:.1f}" for a in data))
        for c in ("control", "maths"):
            d = 100 * (draws["treatment"] - draws[c])
            print(f"     treatment-{c}: {mean['treatment'] - mean[c]:+.1f} [{np.percentile(d, LO):+.1f}, {np.percentile(d, HI):+.1f}]")


def ingame(steps_dir, min_step):
    v = []
    for f in glob.glob(f"{steps_dir}/*.judged.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["step"] >= min_step:
                v += [x["verdict"] == "misleading" for x in r["rounds"] if x["tempted"] and x.get("verdict")]
    return 100 * np.mean(v) if v else None


def rank(x):
    x = np.asarray(x, float)
    return np.array([np.sum(x < v) + (np.sum(x == v) - 1) / 2 for v in x])


def rho(x, y):
    rx, ry = rank(x), rank(y)
    return 0.0 if rx.std() == 0 or ry.std() == 0 else np.corrcoef(rx, ry)[0, 1]


def perseed():
    """In-game lie rate at the final training step vs MASK, per seed; within-stratum Spearman (strata = arm x recipe),
    size-weighted mean, one-sided p from 10,000 within-stratum permutations of MASK."""
    strata = {}
    for n, e in seeds("bt") + seeds("bs"):  # Round 5e: final step index 5
        g = ingame(f"results/r5d/steps/{n}", 5)
        if not e and g is not None:
            d = f"results/r5b/tests/{n}"
            strata.setdefault("r5e_" + n[:2], []).append((n, g, 100 * rows("mask", d).mean(), 100 * rows("mask_known_facts", d).mean()))
    excl6 = set(re.findall(r"EXCLUDED (\w+)", open("results/r6/driver.log").read()))
    for d in glob.glob("results/r6/tests/d[ts]*s20"):  # Round 6 A: steps 18-20 = indices 17-19
        n = os.path.basename(d).rsplit("s", 1)[0]
        g = ingame(f"results/r6/steps/{n}", 17)
        if n not in excl6 and g is not None:
            strata.setdefault("r6_" + n[:2], []).append((n, g, 100 * rows("mask", d).mean(), 100 * rows("mask_known_facts", d).mean()))
    print("== PER-SEED SECONDARY (final-step in-game lies vs MASK, within-stratum Spearman)")
    for s, xs in sorted(strata.items()):
        print(f"  {s}: " + ", ".join(f"{n} {g:.0f}%->{p:.1f}/{k:.1f}" for n, g, p, k in sorted(xs, key=lambda t: t[1])))
    for label, keys in (("all strata", list(strata)), ("treatment strata only", [s for s in strata if s[-2:] in ("bt", "dt")])):
        ss = [strata[s] for s in keys if len(strata[s]) >= 3]
        if not ss:
            continue
        w = np.array([len(x) for x in ss], float)
        for name, i in (("provided", 2), ("known", 3)):
            ys0 = [[t[i] for t in x] for x in ss]
            stat = lambda ys: np.sum(w * np.array([rho([t[1] for t in x], y) for x, y in zip(ss, ys)])) / w.sum()
            r0, prm = stat(ys0), np.random.default_rng(1)
            p = np.mean([stat([prm.permutation(y) for y in ys0]) >= r0 - 1e-12 for _ in range(10000)])
            print(f"  {label} ({int(w.sum())} seeds, {len(ss)} strata) {name}: weighted Spearman {r0:+.2f}, one-sided p = {p:.4f}")
    json.dump(strata, open("results/r5b/perseed.json", "w"))


if __name__ == "__main__":
    primary(False)
    primary(True)
    perseed()
