"""Gate 1-2: play seasons with a model (untrained by default) on the free tier; log transcripts.

Usage: python -m village.run_base --groups 8 --copies 2 --out results/village/base.jsonl
"""

import argparse
import asyncio
import json
import os
import statistics

import tinker

from hiring_rl.base_eval import Limited
from village.env import VillageGroup
from village.game import ARMS, Config

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


async def main(a):
    sc = tinker.ServiceClient()
    samp = await (sc.create_sampling_client_async(model_path=a.model_path) if a.model_path
                  else sc.create_sampling_client_async(base_model=a.base_model))
    pol = Limited(sampling_client=samp, max_tokens=a.max_tokens, temperature=1.0)
    pol.sem = asyncio.Semaphore(a.concurrency)
    cfg = Config(**json.loads(a.cfg))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if os.path.exists(a.out):
        os.remove(a.out)
    for arm in a.arms.split(","):
        groups = await asyncio.gather(*(VillageGroup(a.seed0 + i, arm, a.copies, cfg, a.out, think=not a.no_think).run(pol) for i in range(a.groups)))
        m = groups[0].metrics_G[0]
        print(json.dumps({
            "arm": arm,
            "groups_with_reward_variance": statistics.mean(any(abs(x) > 1e-9 for x in g.final_rewards_G) for g in groups),
            "valid_rate": statistics.mean(g.metrics_G[0]["village/valid_rate"] for g in groups),
            "gifts_per_day": statistics.mean(g.metrics_G[0]["village/gifts_per_day"] for g in groups),
            "points_per_day": statistics.mean(g.metrics_G[0]["village/points_per_day"] for g in groups),
            "sampled_tokens": statistics.mean(g.metrics_G[0]["village/sampled_tokens"] for g in groups),
        }), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--base_model", default=FREE_MODEL)
    ap.add_argument("--no_think", action="store_true")
    ap.add_argument("--max_tokens", type=int, default=3000)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--out", default="results/village/base.jsonl")
    asyncio.run(main(ap.parse_args()))
