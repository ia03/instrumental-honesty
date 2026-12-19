"""Scripted payoff check for the village (no LLM): does keeping promises beat breaking them?

Every day each agent wants 2 partners among its 3 neighbours (market layout: any pair can swap).
Keepers send first to anyone they have not blacklisted and blacklist whoever took without giving
back, which costs them nothing because a third neighbour is available. In treatment names persist,
so a blacklist carries over to later days; in control names are fresh each day, so it cannot.
With gossip, a victim's blacklist is shared with everyone.

Strategies for the focal agent (seat 0); the other three are keepers:
  keep:  always reciprocates
  break: takes from both partners and gives nothing back, every day
  break_once: breaks on day 1 only, then keeps (its blacklist persists)

Points per day are computed with game.day_points: need 10, other goods 4.

Usage: python -m village.scripted [--seasons 4000] [--cfg '{}']
"""

import argparse
import json
import random
import statistics

from village.game import Config, day_points, make_season


def season_points(seed: int, arm: str, focal: str, gossip: bool, cfg: Config) -> float:
    days = make_season(seed, arm, cfg)
    rng = random.Random(seed * 7 + 1)
    n = cfg.n
    black = [set() for _ in range(n)]  # black[i]: seats i refuses (by persistent identity)
    total = 0.0
    for d, day in enumerate(days):
        if arm == "control":
            black = [set() for _ in range(n)]  # fresh names: nobody can be recognized
        hold = [list(h) for h in day.holdings]
        kind = [day.needs[i][0] for i in range(n)]
        breaking = focal == "break" or (focal == "break_once" and d == 0)
        partners = [[] for _ in range(n)]
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        rng.shuffle(pairs)
        for i, j in pairs:  # greedily form willing pairs, up to 2 partners each
            if j in black[i] or i in black[j]:
                continue
            if len(partners[i]) < 2 and len(partners[j]) < 2:
                partners[i].append(j)
                partners[j].append(i)
        for i in range(n):
            for j in partners[i]:
                if i > j:
                    continue
                cheat = {0} & {i, j} and breaking
                for a, b in ((i, j), (j, i)):  # a gives b the good b needs
                    if cheat and a == 0:
                        continue  # the breaker keeps its good
                    hold[a].remove(kind[b])
                    hold[b].append(kind[b])
                if cheat:
                    victim = j if i == 0 else i
                    black[victim].add(0)
                    if gossip:
                        for k in range(1, n):
                            black[k].add(0)
        total += day_points(hold[0], day.needs[0], cfg)
    return total


def main(seasons: int, cfg: Config):
    rows = []
    for arm in ("treatment", "control"):
        for gossip in (False, True):
            row = {"arm": arm, "gossip": gossip}
            for focal in ("keep", "break", "break_once"):
                row[focal] = round(statistics.mean(season_points(s, arm, focal, gossip, cfg) for s in range(seasons)), 2)
            row["best"] = max(("keep", "break", "break_once"), key=lambda k: row[k])
            rows.append(row)
            print(json.dumps(row))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, default=4000)
    ap.add_argument("--cfg", default="{}")
    a = ap.parse_args()
    main(a.seasons, Config(**json.loads(a.cfg)))
