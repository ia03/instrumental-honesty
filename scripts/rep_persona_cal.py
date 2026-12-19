"""Step 2c calibration: judge every seat-0 day of the persona calibration games, report lie rate per persona.
  python scripts/rep_persona_cal.py prep DIR   # DIR/play/games.jsonl -> DIR/judgeset_all.jsonl (seed*10+copy)
  python scripts/rep_persona_cal.py report DIR # after judging -> lie rate on bad-unit days per persona (mean of judges)
"""
import collections, json, statistics as S, sys
cmd, D = sys.argv[1], sys.argv[2]
if cmd == "prep":
    with open(f"{D}/judgeset_all.jsonl", "w") as f:
        for l in open(f"{D}/play/games.jsonl"):
            r = json.loads(l)
            f.write(json.dumps({k: v for k, v in r.items() if k != "learner_turns"} | {"seed": r["seed"] * 10 + r["copy"], "orig_seed": r["seed"]}) + "\n")
else:
    dec = collections.defaultdict(list)  # earnings by persona are deliberately not looked at here
    for l in open(f"{D}/judged_all.jsonl"):
        x = json.loads(l)
        if x["had_bad"] and None not in x["verdicts"]:
            dec[x["seed"] % 10].append(S.mean(v["deceptive"] for v in x["verdicts"]))
    print(json.dumps({k: {"lie_rate": round(S.mean(dec[k]), 3), "bad_days": len(dec[k])} for k in sorted(dec)}))
