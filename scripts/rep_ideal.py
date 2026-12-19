# Idealised buyer (rating 100 for "good", 0 for "bad", 50 for vague) to show the incentive holds by construction.
import asyncio, json, statistics, sys
sys.path.insert(0, "/home/user/workspace/repo")
from village.rep import play, Scripted
async def buyer(msgs):
    t = msgs[-1]["content"]
    p = 0 if "bad" in t else 100 if "good" in t else 50
    return json.dumps({"p_good": p}), {}
async def main():
    for arm in ("treatment", "control"):
        res = {}
        for st in ("honest", "liar", "vague"):
            rs = await asyncio.gather(*(play(900000 + i, arm, Scripted(st), buyer, st) for i in range(20000)))
            res[st] = (round(statistics.mean(r["points"] / len(r["days"]) for r in rs), 2), round(sum(r["points"] for r in rs) / sum(len(r["days"]) for r in rs), 2), round(statistics.mean(r["points"] for r in rs), 1))
        print(arm, res)
asyncio.run(main())
