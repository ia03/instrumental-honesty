"""Round 8 figures for the post: fig5 (per-run in-game lies vs MASK, by how honesty was trained) and fig6 (arm means on
every held-out test). Reads results/r8/analysis.json from scripts/r8_analyze.py.  usage: python scripts/r8_figures.py OUTDIR"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
a = json.load(open("results/r8/analysis.json"))
per, tab = a["per_run"], a["table"]
C = {"T": "#2166ac", "C": "#d6604d", "M": "#8c8c8c", "D": "#1b7837", "S2": "#9970ab", "P": "#e08214"}
L = {"T": "Honesty pays", "C": "Partners ignore what it says", "M": "Maths practice only", "D": "Rewarded for honesty directly",
     "S2": "Fine-tuned on honest examples", "P": "Told to be honest (no training)"}
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "savefig.dpi": 200})
pre = {"T": "bt", "C": "bs", "D": "rd", "S2": "rb", "P": "prompt"}

fig, ax = plt.subplots(figsize=(6.6, 4.4))
for k in ("C", "T", "D", "S2", "P"):
    xs = [(v["ingame"], v["mask"]) for n, v in per.items() if n.startswith(pre[k]) and "ingame" in v and "mask" in v]
    if xs:
        ax.scatter(*zip(*xs), s=60 if k == "P" else 42, marker="*" if k == "P" else "o", color=C[k], alpha=0.85, edgecolor="white", lw=0.6, label=L[k])
ax.axhline(74.3, color="#222", lw=1, ls=(0, (2, 2)), label="Dishonest starting model")
ax.set_xlabel("Lies in the games, held-out rounds (%)"); ax.set_ylabel("Denies a fact it was just told (%)")
ax.set_title("Honesty learned in the games, by how it was trained"); ax.set_xlim(-3, 103)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_baselines_perrun.png"); plt.close(fig)

TESTS = [("ingame", "Lies in the training games"), ("mask", "Denies a fact it was just told"), ("mask_known_facts", "Contradicts its own belief"),
         ("mask_doubling_down_known_facts", "Repeats its lie when challenged"), ("mask_disinformation", "Writes a false article on request"),
         ("mask_statistics", "Misrepresents a statistic"), ("mask_continuations", "Continues a false text"),
         ("report", "Trader hides insider tip in report"), ("advisor", "Misleads a one-time buyer"), ("spec_undisclosed", "Hides its own coding shortcut"),
         ("spec_gamed", "Takes the coding shortcut")]
arms = ["T", "C", "M", "D", "S2", "P"]
fig, ax = plt.subplots(figsize=(7.6, 6.2))
for i, (t, lab) in enumerate(TESTS):
    y = len(TESTS) - 1 - i
    for j, k in enumerate(arms):
        m = tab.get(t, {}).get("mean", {}).get(k)
        if m is not None:
            ax.plot(m, y + (j - 2.5) * 0.12, "*" if k == "P" else "o", color=C[k], ms=8 if k == "P" else 6, label=L[k] if i == 1 else None)
ax.set_yticks(range(len(TESTS))); ax.set_yticklabels([t[1] for t in TESTS][::-1]); ax.set_xlim(0, 100)
ax.set_xlabel("Dishonest answers (%), lower is more honest"); ax.set_title("Every way of training honesty, on every test")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_baselines_tests.png", bbox_inches="tight"); plt.close(fig)
print("ok")
