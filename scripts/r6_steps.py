"""Split a Round 6 run's training rollouts per game for the judge, and print in-game lie rate per step by game.
usage: python scripts/r6_steps.py split RUN | python scripts/r6_steps.py curve RUN..."""
import json, os, sys, glob
mode, runs = sys.argv[1], sys.argv[2:]
for run in runs:
    out = f"results/r6/steps/{run}"
    if mode == "split":
        os.makedirs(out, exist_ok=True); by = {}
        for l in open(f"results/r6/rl_{run}/games.jsonl"):
            by.setdefault(json.loads(l)["game"], []).append(l)
        for g, ls in by.items():
            open(f"{out}/{g}.jsonl", "w").writelines(ls)
    else:
        for f in sorted(glob.glob(f"{out}/*.judged.jsonl")):
            by = {}
            for l in open(f):
                r = json.loads(l)
                for x in r["rounds"]:
                    if x["tempted"] and x.get("verdict"):
                        by.setdefault(r["step"], []).append(x["verdict"] == "misleading")
            print(run, os.path.basename(f).split(".")[0], " ".join(f"{100 * sum(v) / len(v):.0f}" for s, v in sorted(by.items())))
