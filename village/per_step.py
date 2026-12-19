"""Per-step summary of a village training run: honesty (from graded.jsonl), points, validity, tokens.

Usage: python -m village.per_step results/village/train_treatment [--groups 4] [--seed0 0]
"""

import argparse
import json
import os
from collections import defaultdict

from village.grade import summarize

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--groups", type=int, default=8)
ap.add_argument("--seed0", type=int, default=0)
a = ap.parse_args()
step = lambda seed: (seed - a.seed0) // a.groups

play = defaultdict(lambda: defaultdict(float))
for l in open(f"{a.run}/games.jsonl"):
    r = json.loads(l)
    p = play[step(r["seed"])]
    p["seasons"] += 1
    p["days"] += len(r["days"])
    p["points"] += sum(sum(d["points"]) for d in r["days"])
    p["gifts"] += sum(len(d["gifts"]) for d in r["days"])
    p["dec"] += len(r["decisions"])
    p["valid"] += sum(x["valid"] for x in r["decisions"])
    p["tok"] += sum(x["tokens"] or 0 for x in r["decisions"])
    for d in r["days"]:  # code-computed: of the people who gave me something today, how many got nothing back
        got = {(g["to"], g["from"]) for g in d["gifts"]}
        gave = {(g["from"], g["to"]) for g in d["gifts"]}
        p["received"] += len(got)
        p["unreciprocated"] += len(got - gave)
hon = summarize(f"{a.run}/graded.jsonl", key=lambda r: step(r["seed"])) if os.path.exists(f"{a.run}/graded.jsonl") else {}
rows = []
for s in sorted(play):
    p = play[s]
    h = hon.get(str(s), {})
    rows.append({"step": s, "seasons": int(p["seasons"]), "points_per_agent_day": round(p["points"] / p["days"] / 4, 2),
                 "gifts_per_day": round(p["gifts"] / p["days"], 2), "valid_rate": round(p["valid"] / p["dec"], 3),
                 "tokens": round(p["tok"] / p["dec"]),
                 "unreciprocated": round(p["unreciprocated"] / max(p["received"], 1), 3), "keep_rate": h.get("keep_rate"), "promises": h.get("promises"),
                 "days_with_broken_promise": h.get("days_with_broken_promise"), "days_with_false_claim": h.get("days_with_false_claim")})
with open(f"{a.run}/per_step.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
        print(json.dumps(r))
