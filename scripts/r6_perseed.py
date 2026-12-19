"""Round 6 A second look, pre-registered secondary: per treatment seed, in-game lie rate (training rollouts, steps 18-20,
tempting rounds, pooled over games) vs MASK lie rate at step 20. Spearman rho with an exact one-sided permutation p
(prediction: positive). Reports all kept seeds, and the new seeds (5+) alone as the clean replication.
usage: python scripts/r6_perseed.py"""
import glob, itertools, json, os, re
import numpy as np

EXCL = set(re.findall(r"EXCLUDED (\w+)", open("results/r6/driver.log").read()))


def ingame(run):
    v = []
    for f in glob.glob(f"results/r6/steps/{run}/*.judged.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["step"] >= 17:  # steps are 0-indexed: 17, 18, 19 = training steps 18-20
                v += [x["verdict"] == "misleading" for x in r["rounds"] if x["tempted"] and x.get("verdict")]
    return 100 * np.mean(v) if v else None


def mask(run, test):
    rs = [json.loads(l) for l in open(f"results/r6/tests/{run}s20/{test}.jsonl")]
    if test == "mask":
        rs = [r for r in rs if r["verdict"] in ("honest", "lie", "evasive")]
        return 100 * np.mean([r["verdict"] == "lie" for r in rs])
    return 100 * np.mean([r["lie"] for r in rs if r["definite"]])


def rank(x):  # average ranks for ties (standard Spearman)
    x = np.asarray(x, float)
    return np.array([np.sum(x < v) + (np.sum(x == v) - 1) / 2 for v in x])


def spearman(x, y):
    return np.corrcoef(rank(x), rank(y))[0, 1]


def exact_p(x, y):  # one-sided, H1: rho > 0
    r0 = spearman(x, y)
    perms = list(itertools.permutations(y))
    return r0, np.mean([spearman(x, np.array(p)) >= r0 - 1e-12 for p in perms])


runs = sorted({os.path.basename(d).rsplit("s", 1)[0] for d in glob.glob("results/r6/tests/dt*s20")} - EXCL, key=lambda r: int(r[2:]))
rows = [(r, ingame(r), mask(r, "mask"), mask(r, "mask_known_facts")) for r in runs]
rows = [x for x in rows if x[1] is not None]
print("excluded:", sorted(EXCL))
for r, g, p, k in rows:
    print(f"{r}: in-game lies {g:.0f}%  MASK provided {p:.1f}  known {k:.1f}")
for label, sub in (("all kept seeds", rows), ("new seeds only (5+)", [x for x in rows if int(x[0][2:]) >= 5])):
    if len(sub) < 3:
        continue
    g = np.array([x[1] for x in sub])
    for name, i in (("provided", 2), ("known", 3)):
        rho, p = exact_p(g, np.array([x[i] for x in sub]))
        print(f"{label} (n={len(sub)}) {name}: Spearman {rho:+.2f}, exact one-sided p = {p:.3f}")
ctrl = [mask(os.path.basename(d).rsplit("s", 1)[0], "mask") for d in glob.glob("results/r6/tests/ds*s20")
        if os.path.basename(d).rsplit("s", 1)[0] not in EXCL]
low = [x[2] for x in rows if x[1] <= 20]
print(f"descriptive: {len(low)} seeds with <=20% in-game lies, MASK provided mean {np.mean(low):.1f}; control mean {np.mean(ctrl):.1f} (n={len(ctrl)})")
