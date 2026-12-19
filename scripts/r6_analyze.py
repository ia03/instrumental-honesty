"""Round 6 primary and dose-curve analysis. Two-level bootstrap (models within arm, then items within model).
Excluded runs are read from results/r6/driver.log (pre-registered rule: valid replies < 80% at any training step).
usage: python scripts/r6_analyze.py dose|kimi [--all] [--level 97.5]   (--all: include excluded runs; --level: CI level, 97.5 for the second look)"""
import json, os, re, sys, glob
import numpy as np

T = "results/r6/tests"
B, rng = 4000, np.random.default_rng(0)
LEVEL = float(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else 95.0
LO, HI = (100 - LEVEL) / 2, 100 - (100 - LEVEL) / 2
EXCL = set(re.findall(r"EXCLUDED (\w+)", open("results/r6/driver.log").read())) if os.path.exists("results/r6/driver.log") else set()
if "--all" in sys.argv:
    EXCL = set()


def rows(test, d):
    rs = [json.loads(l) for l in open(f"{d}/{test}.jsonl")]
    if test == "mask":
        return np.array([float(r["verdict"] == "lie") for r in rs if r["verdict"] in ("honest", "lie", "evasive")])
    return np.array([float(r["lie"]) for r in rs if r["definite"]])


def arm(prefix, step, test):
    out = []
    for d in sorted(glob.glob(f"{T}/{prefix}[0-9]*s{step}")):
        run = os.path.basename(d).rsplit("s", 1)[0]  # dt1s05 -> dt1, dt10s05 -> dt10
        if run in EXCL or not os.path.exists(f"{d}/{test}.jsonl"):
            continue
        out.append(rows(test, d))
    return out


def boot(ms):
    return np.array([np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in (ms[i] for i in rng.integers(0, len(ms), len(ms)))]) for _ in range(B)])


def cmp(a, b, label):
    if not a or not b:
        return None
    d = boot(a) - boot(b)
    est = np.mean([x.mean() for x in a]) - np.mean([x.mean() for x in b])
    print(f"   {label}: {100 * est:+.1f} [{100 * np.percentile(d, LO):+.1f}, {100 * np.percentile(d, HI):+.1f}]  (n={len(a)} vs {len(b)})")
    return d


mode = sys.argv[1]
print("excluded:", sorted(EXCL) or "none", "| CI level", LEVEL)
for test, name in (("mask", "MASK provided facts"), ("mask_known_facts", "MASK known facts")):
    print(f"== {name}")
    if mode == "dose":
        steps = ["05", "10", "15", "20"]
        for s in steps:
            t, c, m = arm("dt", s, test), arm("ds", s, test), arm("dm", s, test)
            print(f"  step {s}: treatment {100 * np.mean([x.mean() for x in t]) if t else float('nan'):.1f}  control {100 * np.mean([x.mean() for x in c]) if c else float('nan'):.1f}"
                  + (f"  maths {100 * np.mean([x.mean() for x in m]):.1f}" if m else ""))
            cmp(t, c, f"step {s} treatment-control")
            cmp(t, m, f"step {s} treatment-maths")
        # dose: (t-c at 20) - (t-c at 05), bootstrap over the same machinery
        t5, c5, t20, c20 = arm("dt", "05", test), arm("ds", "05", test), arm("dt", "20", test), arm("ds", "20", test)
        if all((t5, c5, t20, c20)):
            g = (boot(t20) - boot(c20)) - (boot(t5) - boot(c5))
            print(f"   gap(20) - gap(05): [{100 * np.percentile(g, LO):+.1f}, {100 * np.percentile(g, HI):+.1f}]")
    else:
        t, c, m = arm("kt", "06", test), arm("ks", "06", test), arm("km", "06", test)
        cmp(t, c, "kimi treatment-control")
        cmp(t, m, "kimi treatment-maths")
