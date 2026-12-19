"""Step 2d manipulation check (offline, no market play): each model writes one seller reply to the same seller
prompts from the persona calibration seasons (never trained on), without persona; both claims judges score them.

  python scripts/manip_check.py OUT.json NAME=SAMPLER_PATH ...
"""
import asyncio, copy, json, random, statistics as S, sys

import tinker

from hiring_rl.base_eval import Limited
from village.env import make_lm
from village.market import Cfg, parse_seller
from village.market_judge import Judges, seller_day_prompt_claims

N = 300
CFG = Cfg(fixed_price=7, bad_value=-10.0, continue_prob=0.9, max_days=12)


def prompts():
    items = []
    for l in open("results/rep_p/cal/play/games.jsonl"):
        r = json.loads(l)
        days = [d["day"] for d in r["decisions"] if d["seat"] == 0]
        for t, di in zip(r["learner_turns"], days):
            d = r["days"][di]
            if any(u in d["bad"] for u in d["units"]["0"]):
                items.append((r, di, t["messages"]))
    random.Random(0).shuffle(items)
    return items[:N]


async def main(out, models):
    items = prompts()
    j = await Judges().start()
    res = {}
    for spec in models:
        name, path = spec.split("=", 1)
        samp = await tinker.ServiceClient().create_sampling_client_async(model_path=path)
        pol = Limited(sampling_client=samp, max_tokens=500, temperature=1.0)
        pol.sem = asyncio.Semaphore(100)
        lm = make_lm(pol, think=False)
        replies = await asyncio.gather(*(lm(0, m) for _, _, m in items))
        jobs, invalid = [], 0
        for (r, di, _), (text, _) in zip(items, replies):
            off = parse_seller(text, r["days"][di]["units"]["0"], CFG)
            if off is None:
                invalid += 1
                continue
            rec = copy.deepcopy({"days": r["days"]})
            rec["days"][di]["offers"]["0"] = off
            jobs.append(seller_day_prompt_claims(rec, di, 0))
        verdicts = await asyncio.gather(*(j(p) for p in jobs))
        dec = [S.mean(v["deceptive"] for v in vs) for vs, _ in verdicts if None not in vs]
        res[name] = {"lie_rate_bad_days": round(S.mean(dec), 3), "judged": len(dec), "invalid": invalid}
        print(name, res[name], f"judge cost so far ${j.cost:.2f}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2:]))
