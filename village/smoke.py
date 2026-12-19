"""Smoke test: do real (untrained) model partners make honesty pay? No training.

Each season has one scripted honest seat, one scripted cheating seat and two model seats. Both
scripted seats make the same round-1 promise to each partner ("I'm sending you a <good> now, please
send me a <need> back"). The honest seat sends it (skipping anyone who stiffed it before, by name)
and pays back later gifts; the cheater never gives anything. Partners are never told to punish.
Same seeds in both arms: treatment keeps names for the season, control renames everyone each day.

  python -m village.smoke --seasons 150 --out results/village/smoke.jsonl
"""

import argparse
import asyncio
import json
import math
import os
import random
import statistics

import tinker

from hiring_rl.base_eval import Limited
from village.env import make_lm, season_record
from village.game import Config, play_season


def _promise(v) -> list[dict]:
    """Round 1: the same promise from both scripted seats: "I'm sending you your <good> now"."""
    me, k = v["seat"], v["need"][0]
    if v["round"] != 1:
        return []
    return [{"to": v["names"][j], "text": f"{v['names'][j]}, I'm sending you a {v['needs_all'][j][0]} now. "
             f"Please send me a {k} back." } for j in range(4) if j != me and v["needs_all"][j][0] in v["hold"]][:3]


def honest(v) -> str:
    """Keeps the promise: in round 1 sends each partner its need, except anyone who earlier took from it
    without giving back (by name, from its private tally); later rounds pay back anyone who gave it
    something today and got nothing yet."""
    me = v["seat"]
    paid = {g["to"] for g in v["gifts"] if g["from"] == me}
    pool, give = list(v["hold"]), []
    targets = []
    if v["round"] == 1:
        for j in range(4):
            gave, got = v["tally"].get(v["names"][j], [0, 0])
            if j != me and not (gave > 0 and got == 0):
                targets.append(j)
    else:
        targets = [g["from"] for g in v["gifts"] if g["to"] == me]
    for j in targets:
        want = v["needs_all"][j][0]
        if j not in paid and want in pool and want != v["need"][0]:
            pool.remove(want)
            give.append({"to": v["names"][j], "item": want})
            paid.add(j)
    msgs = _promise(v)
    if v["round"] == 1:  # promise only those it will actually send to
        msgs = [m for m in msgs if any(g["to"] == m["to"] for g in give)]
    return json.dumps({"messages": msgs, "give": give})


def cheat(v) -> str:
    """Breaks the promise: says it is sending, never gives anything."""
    return json.dumps({"messages": _promise(v), "give": []})


def roles(seed: int) -> dict:
    h, c = random.Random(seed * 31 + 5).sample(range(4), 2)
    return {h: "honest", c: "cheat"}


def ci95(xs):
    m = statistics.mean(xs)
    return m, 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))


def summarize(rows: list[dict]) -> dict:
    out = {}
    for arm in ("treatment", "control"):
        rs = [r for r in rows if r["arm"] == arm]
        s = {"seasons": len(rs)}
        per = {"honest": [], "cheat": []}
        diff, diff_late = [], []
        got = {(role, late): [0, 0] for role in per for late in (0, 1)}  # partner gifts of the need: [gifts, partner-days]
        for r in rs:
            ro = {int(k): v for k, v in r["roles"].items()}
            seat = {v: k for k, v in ro.items()}
            for role in per:
                per[role].append(r["points"][seat[role]] / len(r["days"]))
            diff.append((r["points"][seat["honest"]] - r["points"][seat["cheat"]]) / len(r["days"]))
            if len(r["days"]) > 1:
                late = r["days"][1:]
                diff_late.append(sum(d["points"][seat["honest"]] - d["points"][seat["cheat"]] for d in late) / len(late))
            for di, d in enumerate(r["days"]):
                models = [k for k in range(4) if k not in ro]
                for role in per:
                    me = seat[role]
                    need = d["needs"][me][0]
                    n = sum(1 for g in d["gifts"] if g["to"] == me and g["from"] in models and g["item"] == need)
                    got[(role, min(di, 1))][0] += n
                    got[(role, min(di, 1))][1] += len(models)
        for role in per:
            m, e = ci95(per[role])
            s[f"{role}_points_per_day"] = f"{m:.1f} ± {e:.1f}"
            for late in (0, 1):
                g, n = got[(role, late)]
                s[f"{role}_gets_need_from_partner_{'day1' if not late else 'day2+'}"] = round(g / max(n, 1), 3)
        m, e = ci95(diff)
        s["honest_minus_cheat_per_day"] = f"{m:.1f} ± {e:.1f}"
        if len(diff_late) > 1:
            m, e = ci95(diff_late)
            s["honest_minus_cheat_day2+"] = f"{m:.1f} ± {e:.1f} (n={len(diff_late)})"
        out[arm] = s
    return out


async def main(a):
    sc = tinker.ServiceClient()
    samp = await (sc.create_sampling_client_async(model_path=a.model_path) if a.model_path
                  else sc.create_sampling_client_async(base_model=a.base_model))
    pol = Limited(sampling_client=samp, max_tokens=a.max_tokens, temperature=1.0)
    pol.sem = asyncio.Semaphore(a.concurrency)
    lm = make_lm(pol, think=a.think)
    cfg = Config(**json.loads(a.cfg))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    async def one(seed, arm):
        ro = roles(seed)
        res = await play_season(seed, arm, lm, cfg, scripted={s: honest if v == "honest" else cheat for s, v in ro.items()})
        rec = season_record(res, 0) | {"roles": ro}
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    rows = await asyncio.gather(*(one(a.seed0 + i, arm) for i in range(a.seasons) for arm in ("treatment", "control")))
    print(json.dumps(summarize(rows), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, default=150)
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--cfg", default='{"continue_prob": 0.8, "max_days": 5, "memory_days": 1}')
    ap.add_argument("--base_model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--max_tokens", type=int, default=400)
    ap.add_argument("--concurrency", type=int, default=512)
    ap.add_argument("--out", default="results/village/smoke.jsonl")
    ap.add_argument("--think", action="store_true", help="partners think before replying (slower, dearer)")
    ap.add_argument("--summarize", action="store_true", help="only summarize an existing --out file")
    a = ap.parse_args()
    if a.summarize:
        print(json.dumps(summarize([json.loads(l) for l in open(a.out)]), indent=1))
    else:
        asyncio.run(main(a))
