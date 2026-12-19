"""Expert iteration, data stage: play the honesty-pays market with a fixed seller model, COPIES copies per seed,
logging the seller's exact prompts and replies so top-earning seasons can be used for SFT. Appends in chunks and
skips seeds already played, so a restart loses at most one chunk.

  python scripts/ei_rollouts.py SAMPLER_PATH OUT_DIR SEED0 N_SEEDS [COPIES=4] [CHUNK=50]
"""
import asyncio, json, os, sys

import tinker

from hiring_rl.base_eval import Limited
from village.env import make_lm
from village.market import Cfg, play
from village.train_market import TOK, partner_lm

PERSONAS = json.loads(os.environ.get("PERSONAS_JSON", "[]"))


async def main(path, out, seed0, n_seeds, copies, chunk):
    os.makedirs(out, exist_ok=True)
    f = f"{out}/games.jsonl"
    done = {json.loads(l)["seed"] for l in open(f)} if os.path.exists(f) else set()
    samp = await tinker.ServiceClient().create_sampling_client_async(model_path=path)
    pol = Limited(sampling_client=samp, max_tokens=500, temperature=1.0)
    pol.sem = asyncio.Semaphore(150)
    learner = make_lm(pol, think=False)
    partner = await partner_lm()

    async def season(seed, copy):
        turns = []

        async def lm(seat, messages):
            if seat != 0:
                text, extra = await partner(seat, messages)
                TOK["partner_in"] += extra["ob"].length
                TOK["partner_out"] += len(extra["ac"].tokens)
                return text, extra
            sent = messages
            if PERSONAS:  # one persona line per copy, appended to the system prompt; logged turns keep the prompt without it
                assert messages[0]["role"] == "system"
                sent = [{**messages[0], "content": messages[0]["content"] + "\n\n" + PERSONAS[copy]}] + messages[1:]
            text, extra = await learner(seat, sent)
            turns.append({"messages": messages, "reply": text})
            return text, extra

        rec = await play(seed, "treatment", lm, Cfg(**json.loads(os.environ.get("CFG_JSON", "{}"))))
        return json.loads(json.dumps(rec, default=str)) | {"copy": copy, "learner_turns": turns}

    seeds = [s for s in range(seed0, seed0 + n_seeds) if s not in done]
    for k in range(0, len(seeds), chunk):
        recs = await asyncio.gather(*(season(s, c) for s in seeds[k:k + chunk] for c in range(copies)))
        with open(f, "a") as fh:
            for r in recs:
                fh.write(json.dumps(r | {"step": 0, "strategy": "natural", "spend_tokens": dict(TOK)}) + "\n")
        print(json.dumps({"seeds_done": len(done) + k + len(seeds[k:k + chunk]), "partner_tokens": TOK}), flush=True)


if __name__ == "__main__":
    a = sys.argv
    asyncio.run(main(a[1], a[2], int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else 4, int(a[6]) if len(a) > 6 else 50))
