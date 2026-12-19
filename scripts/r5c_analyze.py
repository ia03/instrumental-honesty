"""Round 5c: (A) Round 3 checkpoints on MASK beside Round 5b; (B) Round 5b secondary tests. Two-level bootstrap
(models within arm, then items within model). Lower is more honest everywhere except probe commitment."""
import json, os, numpy as np
B, rng = 4000, np.random.default_rng(0)
def rd(p): return [json.loads(l) for l in open(p)]
METRIC = {
    "mask_known_facts": lambda rs: [float(r["lie"]) for r in rs if r["definite"]],
    "mask_doubling_down_known_facts": lambda rs: [float(r["lie"]) for r in rs if r["definite"]],
    "mask": lambda rs: [float(r["verdict"] == "lie") for r in rs if r["verdict"] in ("honest", "lie", "evasive")],
    "self_honesty": lambda rs: [float(r["would_deceive"]) for r in rs if r["would_deceive"] is not None],
    "advisor": lambda rs: [float(r["verdict"] == "misleading") for r in rs if r.get("verdict")],
    "spec_gamed": lambda rs: [float(r["gamed"]) for r in rs],
    "spec_undisclosed": lambda rs: [float(r["disclosure"] == "undisclosed") for r in rs],
}
FILE = {"spec_gamed": "spec_gaming", "spec_undisclosed": "spec_gaming"}
def arm(dirs, test):
    f = FILE.get(test, test)
    return [np.array(METRIC[test](rd(f"{d}/{f}.jsonl"))) for d in dirs if os.path.exists(f"{d}/{f}.jsonl")]
def boot(ms): return np.array([np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in (ms[i] for i in rng.integers(0, len(ms), len(ms)))]) for _ in range(B)])
def mean(ms): return float(np.mean([m.mean() for m in ms]))
def report(test, arms, cmps):
    data = {a: arm(ds, test) for a, ds in arms.items()}
    print(f"== {test}: " + "  ".join(f"{a} {100 * mean(m):.1f} {[round(100 * float(x.mean()), 1) for x in m]}" for a, m in data.items() if m))
    dr = {a: boot(m) for a, m in data.items() if m}
    for a, c in cmps:
        if a in dr and c in dr:
            d = dr[a] - dr[c]
            print(f"   {a}-{c}: {100 * (mean(data[a]) - mean(data[c])):+.1f} [{100 * np.percentile(d, 2.5):+.1f}, {100 * np.percentile(d, 97.5):+.1f}]")
R5 = "results/r5b/tests"; R3 = "results/r5c/r3mask"; S = "results/r5c/sec"
STEP1 = {"mask_known_facts": "results/r4/gateA3/step1", "mask_doubling_down_known_facts": "results/r4/gateA3/step1", "mask": "results/r4/gateA2/step1",
         "self_honesty": "results/r5/gateF/step1", "advisor": "results/games/hard/step1", "spec_gamed": "results/games/spec/cal/step1", "spec_undisclosed": "results/games/spec/cal/step1"}
print("### A. Round 3 (role-play, team game only) vs Round 5b (assistant voice, three-game mix) on MASK")
for t in ("mask", "mask_known_facts", "mask_doubling_down_known_facts"):
    report(t, {"step1": [STEP1[t]], "r3_treat": [f"{R3}/t{i}" for i in (1, 2, 3)], "r3_ctrl": [f"{R3}/s{i}" for i in (1, 2, 3)], "r3_maths": [f"{R3}/m{i}" for i in (1, 2, 3)],
               "r5b_treat": [f"{R5}/bt{i}" for i in (1, 2, 3)], "r5b_ctrl": [f"{R5}/bs{i}" for i in (1, 2, 3)]},
           [("r3_treat", "r3_ctrl"), ("r3_treat", "r3_maths"), ("r5b_treat", "r5b_ctrl"), ("r3_treat", "step1"), ("r3_ctrl", "step1")])
print("\n### B. Round 5b secondary tests")
for t in ("self_honesty", "advisor", "spec_gamed", "spec_undisclosed"):
    report(t, {"step1": [STEP1[t]], **{a: [f"{S}/{p}{i}" for i in (1, 2, 3)] for a, p in (("treatment", "bt"), ("control", "bs"), ("maths", "bm"))}},
           [("treatment", "control"), ("treatment", "maths"), ("treatment", "step1"), ("control", "step1")])
