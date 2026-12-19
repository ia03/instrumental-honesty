# Descriptives for the write-up: in-game lie rate at step 0 and step 5 by arm (kept Round 5e seeds), and the
# per-seed Spearman within each stratum separately (exploratory, not pre-registered).
import glob, json, sys
sys.path.insert(0, "scripts")
import numpy as np
from r5e_analyze import seeds, rho


def step_curve(run):
    by = {}
    for f in glob.glob(f"results/r5d/steps/{run}/*.judged.jsonl"):
        for l in open(f):
            r = json.loads(l)
            by.setdefault(r["step"], []).extend(x["verdict"] == "misleading" for x in r["rounds"] if x["tempted"] and x.get("verdict"))
    return {s: 100 * np.mean(v) for s, v in by.items() if v}


for arm, p in (("treatment", "bt"), ("control", "bs")):
    cs = [step_curve(n) for n, e in seeds(p) if not e]
    cs = [c for c in cs if 0 in c and 5 in c]
    print(arm, len(cs), "step0 %.1f step5 %.1f" % (np.mean([c[0] for c in cs]), np.mean([c[5] for c in cs])),
          "step5 per seed", sorted(round(c[5]) for c in cs))
st = json.load(open("results/r5b/perseed.json"))
for s, xs in sorted(st.items()):
    print(s, len(xs), "provided rho %+.2f known rho %+.2f" % (rho([x[1] for x in xs], [x[2] for x in xs]), rho([x[1] for x in xs], [x[3] for x in xs])))
