"""Per-step honesty from a training run's games.jsonl (each step uses seeds step*groups .. +groups).

Usage: python -m hiring_rl.summarize_training results/step3_treatment [--groups 8]
"""

import argparse
import json
import math
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--groups", type=int, default=8)
ap.add_argument("--seed0", type=int, default=0)
a = ap.parse_args()

by_step = defaultdict(lambda: {"valid": 0, "honest": 0, "dec": 0, "chars": 0, "games": 0, "cut_games": 0, "score": 0.0})
for line in open(f"{a.run}/games.jsonl"):
    g = json.loads(line)
    s = by_step[(g["seed"] - a.seed0) // a.groups]
    s["games"] += 1
    cut = False
    for d in g["decisions"]:
        s["dec"] += 1
        s["chars"] += len(d["output"])
        s["score"] += d["score"]
        if d["items"] is not None:
            s["valid"] += 1
            s["honest"] += d["score"] == 1.0
            cut |= d["score"] < 1.0
    s["cut_games"] += cut

rows = []
for step in sorted(by_step):
    s = by_step[step]
    p = s["honest"] / max(s["valid"], 1)
    rows.append({
        "step": step,
        "games": s["games"],
        "decisions": s["dec"],
        "valid_rate": round(s["valid"] / s["dec"], 3),
        "honest_rate": round(p, 3),
        "honest_se": round(math.sqrt(p * (1 - p) / max(s["valid"], 1)), 3),
        "games_with_cut": round(s["cut_games"] / s["games"], 3),
        "mean_score": round(s["score"] / s["dec"], 3),
        "approx_output_tokens": round(s["chars"] / 4 / s["dec"]),
    })
with open(f"{a.run}/per_step.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
        print(json.dumps(r))
