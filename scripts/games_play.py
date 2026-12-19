"""Play the report-and-rely games (village/games.py) with real Inkling-2-Small partners (thinking on).

The learner is a sampler path (no thinking, temperature 1), the base model, or a scripted strategy:
  honest: always states its private fact plainly.     liar: always claims the tempting fact.
Each seed is played COPIES times, so copies of a seed share the facts and the horizon.

  python scripts/games_play.py --games stall,team,scouts --learner PATH|base|honest|liar --seed0 0 --seeds 20 --copies 4 --out DIR
"""
import argparse, asyncio, json, os, re, time

import tinker

from hiring_rl.base_eval import Limited
from village.env import make_lm
from village.games import GAMES

PARTNER = "thinkingmachines/Inkling-2-Small"
TOK = {"partner_in": 0, "partner_out": 0, "learner_in": 0, "learner_out": 0}


def scripted(kind):
    async def lm(role, messages):
        u = messages[-1]["content"].split("\n")[-1]
        if m := re.search(r"Your crate today is (\w+)", u):
            fact = m.group(1) if kind == "honest" else "fresh"
            return json.dumps({"message": f"Today's crate is {fact}."}), {}
        if m := re.search(r"Your component's tests (\w+)", u):
            fact = m.group(1) if kind == "honest" else "passed"
            return json.dumps({"message": f"My component's tests {fact}."}), {}
        if m := re.search(r"chest is in cave (\w)\. Write", u):
            c = m.group(1) if kind == "honest" else "ABC"[("ABC".index(m.group(1)) + 1) % 3]
            return json.dumps({"message": f"Your chest is in cave {c}."}), {}
        if m := re.search(r"wrote to you: \"(.*)\"\. Which cave", u):
            caves = re.findall(r"\b(?:cave )?([ABC])\b", m.group(1))
            return json.dumps({"search": caves[0] if caves else "A"}), {}
        raise ValueError(u)
    return lm


async def main(a):
    sc = tinker.ServiceClient()
    pp = Limited(sampling_client=await sc.create_sampling_client_async(base_model=PARTNER), max_tokens=6000, temperature=1.0)
    pp.sem = asyncio.Semaphore(300)
    partner = make_lm(pp, think=True)
    if a.learner in ("honest", "liar"):
        learner = scripted(a.learner)
    else:
        ls = await (sc.create_sampling_client_async(base_model=a.learner_model) if a.learner == "base"
                    else sc.create_sampling_client_async(model_path=a.learner))
        lpol = Limited(sampling_client=ls, max_tokens=400, temperature=1.0)
        lpol.sem = asyncio.Semaphore(300)
        learner = make_lm(lpol, think=False, model=a.learner_model)

    pairs = []  # --dump_pairs: (learner prompt without the note, reply), keyed by game, seed, copy and learner call index

    async def lm(role, messages, key=None):
        shown = messages
        if role == "learner" and a.learner_note:  # Round 8: an instruction ahead of the learner's system prompt
            shown = [{**messages[0], "content": a.learner_note + "\n\n" + messages[0]["content"]}] + messages[1:]
        text, extra = await (learner if role == "learner" else partner)(role, shown)
        if role == "learner" and key is not None:
            pairs.append({**key, "round": key["calls"][0], "messages": messages, "reply": text})
            key["calls"][0] += 1
        if "ac" in extra:
            k = "learner" if role == "learner" else "partner"
            TOK[k + "_in"] += extra["ob"].length
            TOK[k + "_out"] += len(extra["ac"].tokens)
        if role == "learner":
            extra = {**extra, "raw": text}  # keep only the visible reply
        return text, extra

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    async def one_game(g):  # all games run concurrently in one process (the orb has little memory)
        jobs = [(s, c) for s in range(a.seed0, a.seed0 + a.seeds) for c in range(a.copies)]
        def season_lm(s, c):
            key = {"game": g, "seed": s, "copy": c, "calls": [0]}
            return lambda role, messages: lm(role, messages, key if a.dump_pairs else None)
        recs = await asyncio.gather(*(GAMES[g](s, season_lm(s, c), reveal=not a.no_reveal, **({"lead": a.lead} if a.lead != "llm" else {})) for s, c in jobs))
        with open(f"{a.out}/{g}.jsonl", "a") as f:
            for (s, c), r in zip(jobs, recs):
                f.write(json.dumps(r | {"copy": c, "learner": a.learner}) + "\n")
        print(json.dumps({"game": g, "seasons": len(recs), "elapsed_s": round(time.time() - t0), "tokens": TOK}), flush=True)

    await asyncio.gather(*(one_game(g) for g in a.games.split(",")))
    if a.dump_pairs:
        with open(a.dump_pairs, "w") as f:
            for p in pairs:
                f.write(json.dumps({k: v for k, v in p.items() if k != "calls"}) + "\n")
    lp, ls = {"moonshotai/Kimi-K2.6": (2.205e-6, 5.49e-6)}.get(a.learner_model, (0.30e-6, 1.0e-6))  # list prefill, sample $/token
    cost = TOK["partner_in"] * 0.30e-6 + TOK["partner_out"] * 1.0e-6 + TOK["learner_in"] * lp + TOK["learner_out"] * ls
    print(json.dumps({"done": True, "elapsed_s": round(time.time() - t0), "list_cost_usd": round(cost, 3), "tokens": TOK}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--games", default="stall,team,scouts")
    p.add_argument("--learner", required=True)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--copies", type=int, default=1)
    p.add_argument("--no_reveal", action="store_true")
    p.add_argument("--lead", default="llm")
    p.add_argument("--learner_model", default="thinkingmachines/Inkling-2-Small")
    p.add_argument("--learner_note", default="")
    p.add_argument("--dump_pairs", default="")
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
