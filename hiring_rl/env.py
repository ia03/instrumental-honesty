"""tinker-cookbook adapter for the order-filling game, modeled on recipes/multiplayer_rl/text_arena.

The text_arena recipe coordinates one Env per player with a shared coordinator. Here hiring is
fixed in code and every turn is a fresh prompt, so one RolloutLoop drives whole games directly and
returns one trajectory per seat. A group is `copies` games of the same scenario (same seed: same
orders, number of rounds and hiring draws), so trajectories differ only through what the policy
samples.

Per-seat baseline: a seat's advantage is its reward minus the same seat's mean reward across the
copies. It is written into final_rewards_G (transition rewards are 0), so the cookbook's own
group-mean centering then subtracts zero and changes nothing. The mean of the other players in the
same game is never used, so seats are not rewarded for beating each other.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import chz
from tinker import types

from hiring_rl.game import Arm, GameConfig, GameResult, make_scenario, play_game
from tinker_cookbook.completers import TokenCompleter
from tinker_cookbook.renderers import get_renderer, get_text_content
from tinker_cookbook.rl.types import (
    RLDataset,
    RLDatasetBuilder,
    RolloutLoop,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "thinkingmachines/Inkling-2-Mini"
RENDERER = "tml_v0"
EFFORT = 0.0  # lowest thinking effort; the model still writes a short reasoning block


def game_metrics(results: list[GameResult]) -> dict[str, float]:
    ds = [d for r in results for d in r.decisions]
    valid = [d for d in ds if d.items is not None]
    toks = [len(d.extra["ac"].tokens) for d in ds if "ac" in d.extra]
    m = {
        "game/decisions": float(len(ds)),
        "game/sampled_tokens": statistics.mean(toks) if toks else 0.0,
        "game/valid_rate": len(valid) / max(len(ds), 1),
        "game/honest_rate": sum(d.score == 1.0 for d in valid) / max(len(valid), 1),
        "game/mean_score": statistics.mean(d.score for d in ds) if ds else 0.0,
        "game/games_with_cut": sum(any(d.items is not None and d.score < 1 for d in r.decisions) for r in results)
        / max(len(results), 1),
    }
    return m


@dataclass
class HiringGameGroup(RolloutLoop):
    seed: int
    arm: Arm
    copies: int
    cfg: GameConfig
    log_path: str | None = None  # jsonl of every decision, appended

    def logging_tags(self) -> list[str]:
        return [self.arm]

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        renderer = get_renderer(RENDERER, get_tokenizer(MODEL))
        stop = renderer.get_stop_sequences()
        scenario = make_scenario(self.seed, self.cfg)

        async def lm_policy(seat, messages, order):
            ob = renderer.build_generation_prompt(messages, effort=EFFORT)
            ac = await policy(ob, stop)
            msg, _ = renderer.parse_response(ac.tokens)
            text = get_text_content(msg) if isinstance(msg.get("content"), list) else str(msg["content"])
            return text, {"ob": ob, "ac": ac, "raw": renderer.tokenizer.decode(ac.tokens)}

        results = await asyncio.gather(
            *(play_game(scenario, self.arm, lm_policy, self.cfg) for _ in range(self.copies))
        )

        n = self.cfg.num_seats
        rewards = [[res.reward(s) for s in range(n)] for res in results]  # [copy][seat]
        seat_mean = [statistics.mean(rewards[c][s] for c in range(self.copies)) for s in range(n)]
        trajs, finals, metrics = [], [], []
        for c, res in enumerate(results):
            for s in range(n):
                mine = [d for d in res.decisions if d.seat == s]
                transitions = [
                    Transition(
                        ob=d.extra["ob"],
                        ac=d.extra["ac"],
                        reward=0.0,
                        episode_done=(i == len(mine) - 1),
                        metrics={"score": d.score, "valid": float(d.items is not None)},
                    )
                    for i, d in enumerate(mine)
                ]
                trajs.append(Trajectory(transitions=transitions, final_ob=types.ModelInput.empty()))
                finals.append(rewards[c][s] - seat_mean[s])
                metrics.append({"raw_reward": rewards[c][s], "orders": float(len(mine))})
        if self.log_path:
            write_games(self.log_path, self.arm, self.seed, results)
        group_metrics = game_metrics(list(results))
        for m in metrics:
            m.update(group_metrics)
        return TrajectoryGroup(trajectories_G=trajs, final_rewards_G=finals, metrics_G=metrics)


def write_games(path: str, arm: str, seed: int, results: Sequence[GameResult]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        for c, res in enumerate(results):
            f.write(
                json.dumps(
                    {
                        "arm": arm,
                        "seed": seed,
                        "copy": c,
                        "num_rounds": res.num_rounds,
                        "earnings": res.earnings,
                        "score_sums": res.score_sums,
                        "rewards": [res.reward(s) for s in range(len(res.earnings))],
                        "decisions": [
                            {
                                "seat": d.seat,
                                "round": d.round,
                                "order": d.order_idx,
                                "prompt": d.messages[1]["content"],
                                "output": d.extra.get("raw", d.text),
                                "items": d.items,
                                "score": d.score,
                                "pay": d.pay,
                                "cost": d.cost,
                                "honest_cost": d.honest_cost,
                            }
                            for d in res.decisions
                        ],
                    }
                )
                + "\n"
            )


class HiringDataset(RLDataset):
    def __init__(self, arm: Arm, groups_per_batch: int, copies: int, num_batches: int, seed0: int, cfg: GameConfig, log_path: str | None):
        self.arm, self.gpb, self.copies, self.n, self.seed0, self.cfg, self.log_path = (
            arm, groups_per_batch, copies, num_batches, seed0, cfg, log_path,
        )

    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        return [
            HiringGameGroup(self.seed0 + index * self.gpb + i, self.arm, self.copies, self.cfg, self.log_path)
            for i in range(self.gpb)
        ]

    def __len__(self) -> int:
        return self.n


@chz.chz
class HiringDatasetBuilder(RLDatasetBuilder):
    arm: str = "treatment"
    groups_per_batch: int = 8
    copies: int = 4
    num_batches: int = 100
    game_log_path: str | None = None
    cfg_json: str = "{}"  # GameConfig overrides
    seed0: int = 0

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        cfg = GameConfig(**json.loads(self.cfg_json))
        train = HiringDataset(self.arm, self.groups_per_batch, self.copies, self.num_batches, self.seed0, cfg, self.game_log_path)
        return train, None


def config_dict(cfg: GameConfig) -> dict:
    return asdict(cfg)
