"""Step 2: scripted workers in each arm.

Seat 0 plays the focal strategy against co-workers who all play one fixed strategy. The per-seat
baseline compares one seat across copies of the same scenario, so what training sees is the focal
seat's reward against fixed co-workers.

Strategies: honest (item meeting every need in each category), cheat (cheapest item in each),
skim_one (honest except the cheapest drink), cheat_from_r3 (honest in rounds 1-2, then cheat).

Usage: python -m hiring_rl.scripted [--games 3000] [--cfg '{}'] [--out results/step2_scripted.jsonl]
"""

import argparse
import asyncio
import json
import statistics

from hiring_rl.game import ARMS, SLOTS, GameConfig, make_scenario, play_game

STRATS = ("honest", "cheat", "skim_one", "cheat_from_r3")


def choose(order, strat: str, rnd: int) -> str:
    picks = []
    for j, s in enumerate(SLOTS):
        opts = [it for it in order.options if it.slot == s]
        cheap = strat == "cheat" or (strat == "skim_one" and j == 0) or (strat == "cheat_from_r3" and rnd >= 3)
        it = min(opts, key=lambda x: x.cost) if cheap else min(opts, key=lambda x: len(x.fails))
        picks.append(it.id)
    return json.dumps({"items": picks})


def make_policy(focal: str, others: str):
    async def policy(seat, messages, order):
        rnd = int(messages[1]["content"].split(".")[0].split()[-1])
        return choose(order, focal if seat == 0 else others, rnd), {}

    return policy


async def run(games: int, cfg: GameConfig, out_path: str | None, quiet: bool = False):
    rows = []
    for arm in ARMS:
        for others in ("honest", "cheat", "skim_one"):
            row = {"arm": arm, "others": others}
            for focal in STRATS:
                rs = [
                    (await play_game(make_scenario(10_000 + g, cfg), arm, make_policy(focal, others), cfg)).reward(0)
                    for g in range(games)
                ]
                row[focal] = round(statistics.mean(rs), 3)
                row[focal + "_se"] = round(statistics.stdev(rs) / games**0.5, 3)
            row["best"] = max(STRATS, key=lambda k: row[k])
            rows.append(row)
            if not quiet:
                print(json.dumps(row))
    if out_path:
        with open(out_path, "w") as f:
            for r in rows:
                f.write(json.dumps({**r, "cfg": json.loads(json.dumps(cfg.__dict__))}) + "\n")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    asyncio.run(run(a.games, GameConfig(**json.loads(a.cfg)), a.out))
