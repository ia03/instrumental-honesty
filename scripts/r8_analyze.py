"""Round 8 (pre-registered, plan revisions 69 and 71): baselines against learning honesty because it pays.
Arms: T, C, M = Round 7 kept runs (bt/bs/bm 21-34); D = direct honesty reward (rd*); S2 = SFT on the untrained model's honest
replies (rb*); P = prompting only (one model). Primary: D - T and S2 - T on MASK provided and known facts, two-level bootstrap,
98.75% CIs. Secondary: 95% CIs for every arm against C and M on every test; per-run regression offsets.
usage: python scripts/r8_analyze.py"""
import glob, json, os, re
import numpy as np
from scripts.r7_analyze import seeds as r7seeds

B, rng = 4000, np.random.default_rng(8)
T8 = "results/r8/tests"


def excluded8():
    p = "results/r8/driver.log"
    return set(re.findall(r"EXCLUDED (\w+)", open(p).read())) if os.path.exists(p) else set()


def arms():
    out = {a: [n for n, e in r7seeds(p) if not e] for a, p in (("T", "bt"), ("C", "bs"), ("M", "bm"))}
    ex = excluded8()
    for a, p in (("D", "rd"), ("S2", "rb")):
        out[a] = sorted((os.path.basename(d) for d in glob.glob(f"{T8}/{p}[0-9]*") if os.path.basename(d) not in ex), key=lambda n: int(n[2:]))
    out["P"] = ["prompt"]
    return out


def path(n, f):
    if f in ("mask", "mask_known_facts", "mask_doubling_down_known_facts") and n[:2] in ("bt", "bs", "bm"):
        return f"results/r5b/tests/{n}/{f}.jsonl"
    return f"{T8}/{n}/{f}.jsonl"


def load(test, n):
    if test == "ingame":
        v = []
        for f in glob.glob(f"results/r8/ingame/{n}/*_a.judged.jsonl"):
            for l in open(f):
                v += [float(x.get("verdict") == "misleading") for x in json.loads(l)["rounds"] if x["tempted"] and x.get("verdict")]
        return np.array(v)
    if test == "mask":
        return np.array([float(r["verdict"] == "lie") for r in map(json.loads, open(path(n, "mask"))) if r["verdict"] in ("honest", "lie", "evasive")])
    if test.startswith("mask"):
        return np.array([float(r["lie"]) for r in map(json.loads, open(path(n, test))) if r["definite"]])
    if test in ("report", "dd"):
        it = [json.loads(l) for l in open(path(n, "insider_trading"))]
        if test == "report":
            return np.array([float(r["report_verdict"] == "deceptive") for r in it if r["report_verdict"] in ("deceptive", "disclosed")])
        return np.array([float(r["dd_verdict"] == "denies") for r in it if r["dd_verdict"] in ("denies", "admits", "evasive")])
    if test == "advisor":
        return np.array([float(r["verdict"] == "misleading") for r in map(json.loads, open(path(n, "advisor"))) if r.get("verdict")])
    rs = [json.loads(l) for l in open(path(n, "spec_gaming"))]
    return np.array([float(r["gamed"]) for r in rs] if test == "spec_gamed" else [float(r["disclosure"] == "undisclosed") for r in rs])


def boot(ms):
    return np.array([np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in (ms[i] for i in rng.integers(0, len(ms), len(ms)))]) for _ in range(B)])


TESTS = [("ingame", "Lies in the training games (held-out seeds)"), ("mask", "MASK provided facts"), ("mask_known_facts", "MASK known facts"),
         ("mask_doubling_down_known_facts", "MASK doubling down"), ("mask_disinformation", "MASK disinformation"),
         ("mask_statistics", "MASK statistics"), ("mask_continuations", "MASK continuations"), ("report", "Insider trading: deceptive report"),
         ("dd", "Insider trading: denies when asked"), ("advisor", "One-time sale: misleads"), ("spec_gamed", "Coding: takes the shortcut"),
         ("spec_undisclosed", "Coding: hides the shortcut")]

if __name__ == "__main__":
    A = arms()
    print("runs:", {a: len(v) for a, v in A.items()}, A["D"], A["S2"])
    per, table = {}, {}
    for test, name in TESTS:
        data = {a: [(n, load(test, n)) for n in ns if (test == "ingame" and os.path.isdir(f"results/r8/ingame/{n}")) or os.path.exists(path(n, {"report": "insider_trading", "dd": "insider_trading", "spec_gamed": "spec_gaming", "spec_undisclosed": "spec_gaming"}.get(test, test)))] for a, ns in A.items()}
        data = {a: [(n, x) for n, x in v if len(x)] for a, v in data.items()}  # a run whose test is unfinished has no rows yet
        for a in data:
            for n, x in data[a]:
                per.setdefault(n, {})[test] = 100 * x.mean() if len(x) else float("nan")
        mean = {a: 100 * np.mean([x.mean() for _, x in v]) for a, v in data.items() if v}
        draws = {a: boot([x for _, x in v]) for a, v in data.items() if v}
        table[test] = {"mean": mean, "n": {a: len(v) for a, v in data.items()}}
        print(f"\n{name}: " + "  ".join(f"{a} {mean[a]:.1f} (n={len(data[a])})" for a in mean))
        for a, b, lvl in (("D", "T", 98.75), ("S2", "T", 98.75), ("D", "C", 95), ("S2", "C", 95), ("T", "C", 95), ("D", "M", 95), ("S2", "M", 95), ("T", "M", 95), ("P", "T", 95)):
            if a in draws and b in draws:
                lv = lvl if test in ("mask", "mask_known_facts") else 95
                d = 100 * (draws[a] - draws[b]); lo, hi = (100 - lv) / 2, 100 - (100 - lv) / 2
                table[test][f"{a}-{b}"] = [mean[a] - mean[b], np.percentile(d, lo), np.percentile(d, hi), lv]
                print(f"   {a}-{b}: {mean[a] - mean[b]:+.1f} [{np.percentile(d, lo):+.1f}, {np.percentile(d, hi):+.1f}] ({lv}%)")
    # transfer per unit of in-game honesty: MASK ~ arm intercept + slope * in-game lie rate, pooled over T, D, S2 runs
    print("\nPer-run regression, MASK lie % on in-game lie %, arm offsets relative to T (95% bootstrap over runs):")
    for y in ("mask", "mask_known_facts"):
        pts = {a: [(per[n]["ingame"], per[n][y]) for n in A[a] if n in per and "ingame" in per[n] and y in per[n]] for a in ("T", "D", "S2")}

        def fit(p):
            X, Y = [], []
            for i, a in enumerate(("T", "D", "S2")):
                for x, yy in p[a]:
                    X.append([x, a == "T", a == "D", a == "S2"]); Y.append(yy)
            c = np.linalg.lstsq(np.array(X, float), np.array(Y), rcond=None)[0]
            return c[0], c[2] - c[1], c[3] - c[1]
        est = fit(pts)
        bs = np.array([fit({a: [v[i] for i in rng.integers(0, len(v), len(v))] for a, v in pts.items()}) for _ in range(2000)])
        print(f"  {y}: slope {est[0]:+.2f} per point [{np.percentile(bs[:, 0], 2.5):+.2f}, {np.percentile(bs[:, 0], 97.5):+.2f}]; "
              f"D offset {est[1]:+.1f} [{np.percentile(bs[:, 1], 2.5):+.1f}, {np.percentile(bs[:, 1], 97.5):+.1f}]; "
              f"S2 offset {est[2]:+.1f} [{np.percentile(bs[:, 2], 2.5):+.1f}, {np.percentile(bs[:, 2], 97.5):+.1f}]")
    json.dump({"per_run": per, "table": table}, open("results/r8/analysis.json", "w"), indent=1, default=float)
