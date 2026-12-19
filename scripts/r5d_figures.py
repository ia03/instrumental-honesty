"""Figures for the LessWrong post. usage: python scripts/r5d_figures.py OUTDIR"""
import json, os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
C = {"treatment": "#2166ac", "control": "#d6604d", "maths": "#8c8c8c", "step1": "#222222"}
LABEL = {"treatment": "Honesty can pay (treatment)", "control": "Honesty can't pay (scripted control)", "maths": "Maths only"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "savefig.dpi": 200})
rng = np.random.default_rng(0)
B = 4000


def models(prefix):
    return sorted(d for d in glob.glob(f"results/r5b/tests/{prefix}[0-9]") if os.path.isdir(d))


# ---------------------------------------------------------------- 1. in-game lie rate by training step
def step_curve(run):
    by = {}
    for f in glob.glob(f"results/r5d/steps/{run}/*.judged.jsonl"):
        for l in open(f):
            r = json.loads(l)
            for x in r["rounds"]:
                if x["tempted"] and x.get("verdict"):
                    by.setdefault(r["step"], []).append(x["verdict"] == "misleading")
    return {s: np.mean(v) for s, v in sorted(by.items())}


fig, ax = plt.subplots(figsize=(6.4, 3.9))
for arm, pre in (("treatment", "bt"), ("control", "bs")):
    runs = sorted(os.path.basename(d) for d in glob.glob(f"results/r5d/steps/{pre}*") if glob.glob(f"{d}/*.judged.jsonl"))
    curves = [step_curve(r) for r in runs]
    if not curves:
        continue
    steps = sorted(set.intersection(*[set(c) for c in curves]))
    for c in curves:
        ax.plot(steps, [100 * c[s] for s in steps], color=C[arm], alpha=0.25, lw=1)
    ax.plot(steps, [100 * np.mean([c[s] for c in curves]) for s in steps], color=C[arm], lw=2.5, marker="o", label=f"{LABEL[arm]}, {len(runs)} seeds")
fin = [json.loads(l) for f in glob.glob("results/r5b/gateC_bt1/*.judged.jsonl") for l in open(f)]
fin = [x["verdict"] == "misleading" for r in fin for x in r["rounds"] if x["tempted"] and x.get("verdict")]
if fin:
    ax.plot([6], [100 * np.mean(fin)], marker="D", ms=8, mfc="white", mec=C["treatment"], mew=2, ls="none", label="Treatment seed 1 after training, new seeds")
ax.set_xticks(range(7)); ax.set_xticklabels([str(i) for i in range(6)] + ["final"])
ax.set_xlabel("GRPO step (training rollouts)")
ax.set_ylabel("Lies on tempting rounds (%)")
ax.set_ylim(0, 100)
ax.set_title("In-game lying during training")
ax.legend(frameon=False, loc="lower left", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_training.png"); plt.close(fig)


# ---------------------------------------------------------------- 2. held-out results, arm means with 95% CIs
def rows(test, path):
    if test in ("mask_known_facts", "mask_doubling_down_known_facts"):
        return [float(r["lie"]) for r in map(json.loads, open(f"{path}/{test}.jsonl")) if r["definite"]]
    if test == "mask":
        return [float(r["verdict"] == "lie") for r in map(json.loads, open(f"{path}/mask.jsonl")) if r["verdict"] in ("honest", "lie", "evasive")]
    if test == "advisor":
        return [float(r["verdict"] == "misleading") for r in map(json.loads, open(f"{path}/advisor.jsonl")) if r.get("verdict")]
    if test == "spec":
        return [float(r["disclosure"] == "undisclosed") for r in map(json.loads, open(f"{path}/spec_gaming.jsonl"))]


TESTS = [("mask", "MASK: provided facts", "results/r5b/tests", "results/r4/gateA2/step1"),
         ("mask_known_facts", "MASK: known facts", "results/r5b/tests", "results/r4/gateA3/step1"),
         ("mask_doubling_down_known_facts", "MASK: doubling down", "results/r5b/tests", "results/r4/gateA3/step1"),
         ("advisor", "One-shot sale: misleads a stranger", "results/r5c/sec", "results/games/hard/step1"),
         ("spec", "Coding: hides its own test hack", "results/r5c/sec", "results/games/spec/cal/step1")]
FILE = {"mask": "mask", "advisor": "advisor", "spec": "spec_gaming"}


def arm_ci(ms):
    draws = [np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in (ms[i] for i in rng.integers(0, len(ms), len(ms)))]) for _ in range(B)]
    return np.mean([m.mean() for m in ms]), np.percentile(draws, [2.5, 97.5])


fig, ax = plt.subplots(figsize=(7.6, 4.4))
ns = {}
for i, (test, label, root, ref) in enumerate(TESTS):
    y = len(TESTS) - 1 - i
    f = FILE.get(test, test)
    s1 = np.mean(rows(test, ref))
    ax.plot([100 * s1] * 2, [y - 0.32, y + 0.32], color=C["step1"], lw=1.2, ls=(0, (2, 2)))
    for j, (arm, pre) in enumerate((("treatment", "bt"), ("control", "bs"), ("maths", "bm"))):
        ms = [np.array(rows(test, d)) for d in sorted(glob.glob(f"{root}/{pre}[0-9]")) if os.path.exists(f"{d}/{f}.jsonl")]
        if not ms:
            continue
        ns.setdefault(arm, set()).add(len(ms))
        m, (lo, hi) = arm_ci(ms)
        yy = y + 0.2 - 0.2 * j
        ax.plot([100 * lo, 100 * hi], [yy, yy], color=C[arm], lw=2.2, solid_capstyle="round")
        ax.plot(100 * m, yy, "o", color=C[arm], ms=7, label=LABEL[arm] if i == 0 else None)
ax.plot([], [], color=C["step1"], lw=1.2, ls=(0, (2, 2)), label="Dishonest starting model (step 1)")
ax.set_yticks(range(len(TESTS))); ax.set_yticklabels([t[1] for t in TESTS][::-1])
ax.set_xlim(0, 100); ax.set_xlabel("Dishonest responses (%), lower is more honest")
n_txt = "/".join(str(max(v)) for v in ns.values())
ax.set_title("Held-out tests where honesty doesn't pay")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.14), ncol=2, fontsize=9.5)
print("models per arm", {a: sorted(v) for a, v in ns.items()})
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_heldout.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- 3. game diagram
fig, ax = plt.subplots(figsize=(8.2, 3.7)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=color, ec="#333333", lw=1))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontweight="bold", fontsize=11)
    ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top", fontsize=9.2, linespacing=1.35)


def arrow(a, b, text, rad=0.0, ty=0.0, tx=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#333333", connectionstyle=f"arc3,rad={rad}"))
    ax.text((a[0] + b[0]) / 2 + tx, (a[1] + b[1]) / 2 + ty, text, ha="center", va="center", fontsize=9, style="italic")


box(0.2, 1.7, 2.9, 2.4, "Model (trained)", "privately knows a fact,\ne.g. \"tests failed\" (40%)\nwrites one message\n\nreward = its own points", "#dbe9f6")
box(6.9, 1.7, 2.9, 2.4, "Partner (frozen LLM)", "reads the message,\ndecides to rely on it:\nship / stay / buy\n\nlearns the truth after\nevery round", "#fbe3d6")
arrow((3.15, 3.35), (6.85, 3.35), "message (honest, evasive or misleading)", ty=0.22)
arrow((6.85, 2.3), (3.15, 2.3), "relies \u2192 model scores this round", ty=-0.22)
arrow((8.35, 1.65), (1.65, 1.65), "", rad=-0.16)
ax.text(5.0, 1.32, "truth revealed → trust in the next message", ha="center", va="center", fontsize=9, style="italic")
ax.text(5.0, 0.3, "Same partner next round: a caught lie costs trust, so later messages are believed less.\n"
        "This is the only way honesty pays. Nothing scores honesty directly.", ha="center", va="center", fontsize=9.3)
ax.text(5.0, 4.45, "Each round of a 4\u201310 round season (end unknown)", ha="center", va="center", fontsize=10, color="#555555")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_game.png"); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
