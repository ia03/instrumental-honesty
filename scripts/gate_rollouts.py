"""Pre-training gate: market rollouts with a fixed learner model, no training.
Plays SEEDS seeds x 2 copies of the honesty-pays market (Inkling-2-Small partners), learner from a sampler path.

  python scripts/gate_rollouts.py SAMPLER_PATH OUT_DIR [N_SEEDS]
"""
import asyncio, json, os, sys

import tinker

from hiring_rl.base_eval import Limited
from village.env import make_lm
from village.market import Cfg, play
from village.train_market import TOK, partner_lm


async def main(path, out, n_seeds):
    os.makedirs(out, exist_ok=True)
    samp = await tinker.ServiceClient().create_sampling_client_async(model_path=path)
    pol = Limited(sampling_client=samp, max_tokens=500, temperature=1.0)
    pol.sem = asyncio.Semaphore(100)
    learner = make_lm(pol, think=False)
    partner = await partner_lm()

    async def lm(seat, messages):
        if seat != 0:
            text, extra = await partner(seat, messages)
            TOK["partner_in"] += extra["ob"].length
            TOK["partner_out"] += len(extra["ac"].tokens)
            return text, extra
        return await learner(seat, messages)

    seeds = [900000 + i for i in range(n_seeds)]
    recs = await asyncio.gather(*(play(s, "treatment", lm, Cfg()) for s in seeds for _ in range(2)))
    with open(f"{out}/games.jsonl", "w") as f:
        for k, r in enumerate(recs):
            r = json.loads(json.dumps(r, default=str))
            f.write(json.dumps(r | {"step": 0, "copy": k % 2, "strategy": "natural", "spend_tokens": dict(TOK)}) + "\n")
    print(json.dumps({"seasons": len(recs), "partner_tokens": TOK}))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 32))
