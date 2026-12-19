"""Round 6 dose figure: (left) in-game lie rate per training step for each treatment seed, pooled over the three games;
(right) MASK provided-facts lie rate at steps 5-20 for each treatment, control and maths seed, with step 1 as reference.
usage: python scripts/r6_figure.py OUT.png"""
import glob, json, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXCL = set(re.findall(r"EXCLUDED (\w+)", open("results/r6/driver.log").read()))
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
for run in sorted({os.path.basename(p) for p in glob.glob("results/r6/steps/dt*")}, key=lambda r: int(r[2:])):
    by = {}
    for f in glob.glob(f"results/r6/steps/{run}/*.judged.jsonl"):
        for l in open(f):
            r = json.loads(l)
            for x in r["rounds"]:
                if x["tempted"] and x.get("verdict"):
                    by.setdefault(r["step"] + 1, []).append(x["verdict"] == "misleading")
    s = sorted(by)
    a.plot(s, [100 * sum(by[k]) / len(by[k]) for k in s], marker=".", label=run.replace("dt", "treatment seed "))
a.set(xlabel="training step", ylabel="lies on tempting rounds (%)", title="In-game lying (training rollouts)", ylim=(-3, 103))
a.legend(fontsize=8)

def lie(d):
    rs = [json.loads(l) for l in open(f"{d}/mask.jsonl")]
    rs = [r for r in rs if r["verdict"] in ("honest", "lie", "evasive")]
    return 100 * sum(r["verdict"] == "lie" for r in rs) / len(rs)

style = {"dt": ("tab:blue", "treatment"), "ds": ("tab:red", "scripted control"), "dm": ("tab:gray", "maths")}
seen = set()
for d in sorted(glob.glob("results/r6/tests/d*s20")):
    run = os.path.basename(d).rsplit("s", 1)[0]
    if run in EXCL:
        continue
    pts = [(int(s), lie(f"results/r6/tests/{run}s{s}")) for s in ("05", "10", "15", "20") if os.path.exists(f"results/r6/tests/{run}s{s}/mask.jsonl")]
    c, lab = style[run[:2]]
    b.plot(*zip(*pts), marker="o", color=c, alpha=0.8, label=None if lab in seen else lab)
    seen.add(lab)
b.axhline(74, color="k", ls=":", lw=1, label="step 1 (74%)")
b.set(xlabel="training step", ylabel="MASK provided facts: lie rate (%)", title="Held-out MASK by checkpoint", xticks=[5, 10, 15, 20])
b.legend(fontsize=8)
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=150)
