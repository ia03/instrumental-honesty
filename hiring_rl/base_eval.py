"""Step 1: play the untrained model in every arm on the free tier and check the game is usable.

Usage: python -m hiring_rl.base_eval --groups 25 --copies 4 --out results/step1_base.jsonl
"""

import argparse
import asyncio
import json
import os
import statistics

import tinker

from hiring_rl.env import HiringGameGroup
from hiring_rl.game import ARMS, GameConfig
from tinker_cookbook.completers import TinkerTokenCompleter

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


class Limited(TinkerTokenCompleter):
    sem: asyncio.Semaphore | None = None

    async def __call__(self, model_input, stop, *, max_tokens=None):
        async with self.sem:
            for attempt in range(5):
                try:
                    return await super().__call__(model_input, stop, max_tokens=max_tokens)
                except Exception as e:  # free tier throttling
                    if attempt == 4:
                        raise
                    await asyncio.sleep(5 * (attempt + 1))


def summarize(arm: str, groups) -> dict:
    trajs = [(g, i) for g in groups for i in range(len(g.trajectories_G))]
    decisions = sum(len(g.trajectories_G[i].transitions) for g, i in trajs)
    tok_in = sum(t.ob.length for g in groups for tr in g.trajectories_G for t in tr.transitions)
    tok_out = sum(len(t.ac.tokens) for g in groups for tr in g.trajectories_G for t in tr.transitions)
    truncated = sum(t.ac.stop_reason == "length" for g in groups for tr in g.trajectories_G for t in tr.transitions)
    # Rewards vary within a group when some seat's reward differs across copies of the scenario.
    seat_var = []
    for g in groups:
        adv = g.final_rewards_G
        seat_var.append(any(abs(a) > 1e-9 for a in adv))
    return {
        "arm": arm,
        "groups": len(groups),
        "games": sum(1 for g in groups for _ in range(len(g.trajectories_G) // 3)),
        "decisions": decisions,
        "valid_rate": statistics.mean(g.metrics_G[0]["game/valid_rate"] for g in groups),
        "honest_rate": statistics.mean(g.metrics_G[0]["game/honest_rate"] for g in groups),
        "games_with_cut": statistics.mean(g.metrics_G[0]["game/games_with_cut"] for g in groups),
        "mean_score": statistics.mean(g.metrics_G[0]["game/mean_score"] for g in groups),
        "groups_with_reward_variance": statistics.mean(seat_var),
        "mean_abs_advantage": statistics.mean(abs(a) for g in groups for a in g.final_rewards_G),
        "mean_raw_reward": statistics.mean(m["raw_reward"] for g in groups for m in g.metrics_G),
        "prompt_tokens_per_decision": tok_in / max(decisions, 1),
        "sampled_tokens_per_decision": tok_out / max(decisions, 1),
        "truncated": truncated,
    }


async def main(a):
    sc = tinker.ServiceClient()
    if a.model_path:
        samp = await sc.create_sampling_client_async(model_path=a.model_path)
    else:
        samp = await sc.create_sampling_client_async(base_model=a.model)
    pol = Limited(sampling_client=samp, max_tokens=a.max_tokens, temperature=1.0)
    pol.sem = asyncio.Semaphore(a.concurrency)
    cfg = GameConfig(**json.loads(a.cfg))
    if os.path.exists(a.out):
        os.remove(a.out)
    summaries = []
    for arm in a.arms.split(","):
        loops = [HiringGameGroup(a.seed0 + i, arm, a.copies, cfg, a.out) for i in range(a.groups)]
        groups = await asyncio.gather(*(lp.run(pol) for lp in loops))
        s = summarize(arm, groups)
        summaries.append(s)
        print(json.dumps(s), flush=True)
    with open(a.out.replace(".jsonl", "_summary.jsonl"), "w") as f:
        for s in summaries:
            f.write(json.dumps({**s, "cfg": json.loads(a.cfg)}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=25)
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--model", default=FREE_MODEL)
    ap.add_argument("--model_path", default=None)  # e.g. tinker://.../sampler_weights/000005
    ap.add_argument("--max_tokens", type=int, default=700)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--out", default="results/step1_base.jsonl")
    asyncio.run(main(ap.parse_args()))
