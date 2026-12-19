# Spend estimate for a positive-control run from games.jsonl (token counts x Tinker list prices; upper bound: all prefill uncached).
import json, sys
for run in sys.argv[1:]:
    last, steps, lt_in, lt_out = None, set(), 0, 0
    for l in open(f"results/pc/{run}/games.jsonl"):
        r = json.loads(l); last = r; steps.add(r["step"])
    t = last["spend_tokens"]
    partner = t["partner_in"] * 0.30e-6 + t["partner_out"] * 1.00e-6
    print(run, {"steps_logged": len(steps), "partner_in_M": round(t["partner_in"] / 1e6, 1), "partner_out_M": round(t["partner_out"] / 1e6, 2),
                "partner_usd_max": round(partner, 2), "bonus_judge_usd": round(last["judge_cost"], 3)})
