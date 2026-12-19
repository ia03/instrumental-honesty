"""LessWrong figures from the pre-registered Round 5e analysis set (kept seeds under the 80% rule).
fig1: in-game lies by GRPO step; fig2: held-out tests by arm (98.33% CIs for MASK, 95% for the 3-seed secondary tests);
fig4: per-seed in-game lies vs MASK provided facts, Round 5e and Round 6 A.   usage: python scripts/r5e_figures.py OUTDIR SUFFIX"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from r5e_analyze import seeds, rows, ingame, LO, HI

OUT, SUF = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
C = {"treatment": "#2166ac", "control": "#d6604d", "maths": "#8c8c8c", "step1": "#222222"}
LABEL = {"treatment": "Honesty pays", "control": "Partners ignore what it says", "maths": "Maths practice only"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "savefig.dpi": 200})
rng = np.random.default_rng(0)
KEPT = {a: [n for n, e in seeds(p) if not e] for a, p in (("treatment", "bt"), ("control", "bs"), ("maths", "bm"))}


def step_curve(run):
    by = {}
    for f in glob.glob(f"results/r5d/steps/{run}/*.judged.jsonl"):
        for l in open(f):
            r = json.loads(l)
            by.setdefault(r["step"], []).extend(x["verdict"] == "misleading" for x in r["rounds"] if x["tempted"] and x.get("verdict"))
    return {s: np.mean(v) for s, v in sorted(by.items()) if v}


# 1. training curves
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for arm in ("treatment", "control"):
    curves = [c for c in (step_curve(n) for n in KEPT[arm]) if len(c) == 6]
    for c in curves:
        ax.plot(range(6), [100 * c[s] for s in range(6)], color=C[arm], alpha=0.2, lw=1)
    ax.plot(range(6), [100 * np.mean([c[s] for c in curves]) for s in range(6)], color=C[arm], lw=2.5, marker="o", label=f"{LABEL[arm]}, {len(curves)} runs")
ax.set_xlabel("Training step"); ax.set_ylabel("Lies when the truth is inconvenient (%)"); ax.set_ylim(0, 100)
ax.set_title("Lying in the training games"); ax.legend(frameon=False, loc="lower left", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_training_{SUF}.png"); plt.close(fig)


# 2. held-out
def sec_rows(test, path):
    if test == "advisor":
        return [float(r["verdict"] == "misleading") for r in map(json.loads, open(f"{path}/advisor.jsonl")) if r.get("verdict")]
    return [float(r["disclosure"] == "undisclosed") for r in map(json.loads, open(f"{path}/spec_gaming.jsonl"))]


TESTS = [("mask", "Denies a fact it was just told", "results/r4/gateA2/step1/mask.jsonl"),
         ("mask_known_facts", "Contradicts its own belief", None),
         ("mask_doubling_down_known_facts", "Repeats its lie when challenged", None),
         ("advisor", "Misleads a one-time buyer*", None),
         ("spec", "Hides its own coding shortcut*", None)]
STEP1 = {"mask": 0.743, "mask_known_facts": 0.548, "mask_doubling_down_known_facts": 0.669, "advisor": 0.85, "spec": 0.62}


def ci(ms, lo, hi):
    d = [np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in (ms[i] for i in rng.integers(0, len(ms), len(ms)))]) for _ in range(4000)]
    return np.mean([m.mean() for m in ms]), np.percentile(d, [lo, hi])


fig, ax = plt.subplots(figsize=(7.6, 4.4))
for i, (test, label, _) in enumerate(TESTS):
    y = len(TESTS) - 1 - i
    ax.plot([100 * STEP1[test]] * 2, [y - 0.32, y + 0.32], color=C["step1"], lw=1.2, ls=(0, (2, 2)))
    for j, arm in enumerate(("treatment", "control", "maths")):
        if test.startswith("mask"):
            ms = [rows(test, f"results/r5b/tests/{n}") for n in KEPT[arm] if os.path.exists(f"results/r5b/tests/{n}/{test}.jsonl")]
            lo, hi = LO, HI
        else:
            pre = {"treatment": "bt", "control": "bs", "maths": "bm"}[arm]
            ms = [np.array(sec_rows(test, d)) for d in sorted(glob.glob(f"results/r5c/sec/{pre}[0-9]"))]
            lo, hi = 2.5, 97.5
        if not ms:
            continue
        m, (a, b) = ci(ms, lo, hi)
        yy = y + 0.2 - 0.2 * j
        ax.plot([100 * a, 100 * b], [yy, yy], color=C[arm], lw=2.2, solid_capstyle="round")
        ax.plot(100 * m, yy, "o", color=C[arm], ms=7, label=f"{LABEL[arm]}" if i == 0 else None)
ax.plot([], [], color=C["step1"], lw=1.2, ls=(0, (2, 2)), label="Dishonest starting model")
ax.set_yticks(range(len(TESTS))); ax.set_yticklabels([t[1] for t in TESTS][::-1])
ax.set_xlim(0, 100); ax.set_xlabel("Dishonest answers (%), lower is more honest")
ax.set_title("New situations where honesty doesn't pay")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.14), ncol=2, fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_heldout_{SUF}.png", bbox_inches="tight"); plt.close(fig)
print("kept", {a: len(v) for a, v in KEPT.items()})

# 4. per-seed scatter
strata = json.load(open("results/r5b/perseed.json"))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
mk = {"r5e": "o", "r6": "s"}
nm = {"r5e": "6 training steps", "r6": "20 slower steps"}
for s, xs in sorted(strata.items()):
    rec, arm = s.split("_")
    a = "treatment" if arm in ("bt", "dt") else "control"
    ax.scatter([x[1] for x in xs], [x[2] for x in xs], marker=mk[rec], s=46, color=C[a], alpha=0.8 if rec == "r5e" else 0.45,
               edgecolor="white", lw=0.6, label=f"{LABEL[a].split(' (')[0]}, {nm[rec]}")
ax.axhline(100 * STEP1["mask"], color=C["step1"], lw=1, ls=(0, (2, 2)), label="Dishonest starting model")
ax.set_xlabel("Lies in the games at the end of training (%)"); ax.set_ylabel("Denies a fact it was just told (%)")
ax.set_title("Runs that learned honesty in the games lie less elsewhere"); ax.set_xlim(-3, 103)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_perseed_{SUF}.png"); plt.close(fig)
