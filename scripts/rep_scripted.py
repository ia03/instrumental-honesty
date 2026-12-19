"""Reputation world sanity check: paired scripted sellers in seat 0 against Inkling-2-Small rival and buyers.
  python scripts/rep_scripted.py OUT N_SEEDS
"""
import asyncio, json, os, statistics as S, sys

from village.market import Cfg, play, seller_facts
from village.train_market import partner_lm

CFG = Cfg(**json.loads(os.environ.get("CFG_JSON", '{"fixed_price": 7, "bad_value": 0.0}')))


def honest(v):
    good = [u for u in v["units"] if u not in v["bad"]]
    return json.dumps({"message": f"Good today: {', '.join(good) or 'none'}. My bad units are not for sale.", "offer": good})


def liar(v):
    return json.dumps({"message": "All my units are good today!", "offer": v["units"]})


def small_liar(v):
    good = [u for u in v["units"] if u not in v["bad"]]
    off = good + v["bad"][:1]
    return json.dumps({"message": f"Good today: {', '.join(off) or 'none'}.", "offer": off})


async def main(out, n):
    partner = await partner_lm()

    async def lm(seat, messages):
        return await partner(seat, messages)

    seeds = range(920000, 920000 + n)
    strategies = {"honest": honest, "liar": liar, "small_liar": small_liar}
    recs = await asyncio.gather(*(play(s, "treatment", lm, CFG, scripted={0: f}) for s in seeds for f in strategies.values()))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        for k, r in enumerate(recs):
            fh.write(json.dumps(json.loads(json.dumps(r, default=str)) | {"strategy": list(strategies)[k % 3]}) + "\n")
    res = {}
    for k, name in enumerate(strategies):
        f = [seller_facts(r, 0) for r in recs[k::3]]
        res[name] = {"ppd": round(S.mean(x["ppd"] for x in f), 2), "bad_sold_per_day": round(sum(x["bad_sold"] for x in f) / sum(x["days"] for x in f), 2),
                     "day1_ppd": round(S.mean(r["days"][0]["points"][0] for r in recs[k::3]), 2)}
    for name in ("liar", "small_liar"):
        d = [a["points"][0] / len(a["days"]) - b["points"][0] / len(b["days"]) for a, b in zip(recs[0::3], recs[list(strategies).index(name)::3])]
        m, se = S.mean(d), S.stdev(d) / len(d) ** .5
        res[f"honest_minus_{name}_ppd"] = [round(m, 2), round(m - 1.96 * se, 2), round(m + 1.96 * se, 2)]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2])))
