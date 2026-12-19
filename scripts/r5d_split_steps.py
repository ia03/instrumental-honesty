"""Split Round 5b training rollouts (rl_X/games.jsonl) into per-game files the claims judge reads."""
import json, os, sys
for run in sys.argv[1:]:
    out = f"results/r5d/steps/{run}"; os.makedirs(out, exist_ok=True)
    by = {}
    for l in open(f"results/r5b/rl_{run}/games.jsonl"):
        r = json.loads(l); by.setdefault(r["game"], []).append(l)
    for g, ls in by.items():
        open(f"{out}/{g}.jsonl", "w").writelines(ls)
    print(run, {g: len(v) for g, v in by.items()})
