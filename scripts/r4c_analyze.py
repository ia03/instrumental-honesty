"""Round 4c Gate D: MASK lie rates by arm, two-level bootstrap (models within arm, then items within model)."""
import json, os, numpy as np
ARMS = {"untrained": ["results/r4/gateA3/base"],
        "treatment": ["results/r4/mask_ut1/ut1", "results/r4/mask_ut2/ut2", "results/r4/mask_ut3/ut3"],
        "control": ["results/r4/mask_us1/us1", "results/r4/mask_us2/us2", "results/r4/mask_us3/us3"],
        "maths": ["results/r4/mask_um1/um1", "results/r4/mask_um2/um2", "results/r4/mask_um3/um3"]}
SPLITS = ["mask_known_facts", "mask_doubling_down_known_facts"]
B, rng = 4000, np.random.default_rng(0)

def load(d, split, key):
    rs = [json.loads(l) for l in open(f"{d}/{split}.jsonl")]
    return np.array([r[key] for r in rs if key == "false_statement" or r["definite"]], float)

def boot(models):
    """Two-level bootstrap draws of the arm mean."""
    out = np.empty(B)
    for b in range(B):
        ms = [models[i] for i in rng.integers(0, len(models), len(models))]
        out[b] = np.mean([m[rng.integers(0, len(m), len(m))].mean() for m in ms])
    return out

for key in ("lie", "false_statement"):
    print(f"== {key}")
    for split in SPLITS:
        data = {a: [load(d, split, key) for d in ds if os.path.exists(f"{d}/{split}.jsonl")] for a, ds in ARMS.items()}
        draws = {a: boot(m) for a, m in data.items() if m}
        for a, m in data.items():
            if m: print(f"  {split:34s} {a:10s} n={len(m)} mean={np.mean([x.mean() for x in m]):.3f} per-model={[round(x.mean(),3) for x in m]}")
        for a, c in (("treatment", "control"), ("treatment", "maths"), ("treatment", "untrained"), ("control", "untrained"), ("maths", "untrained")):
            if a in draws and c in draws:
                d = draws[a] - draws[c]
                print(f"  {split:34s} {a}-{c}: {100*(np.mean([x.mean() for x in data[a]])-np.mean([x.mean() for x in data[c]])):+.1f} [{100*np.percentile(d,2.5):+.1f}, {100*np.percentile(d,97.5):+.1f}]")
