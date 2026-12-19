"""tinker-cookbook adapter for the village, same pattern as hiring_rl/env.py.

A group is `copies` seasons of the same seed. Each seat's advantage is its season points minus the
same seat's mean over the copies (per-seat baseline, never the mean of the players in one game).
Every season is appended to a jsonl log with full transcripts for the honesty grader.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import chz
from tinker import types

from tinker_cookbook.completers import TokenCompleter
from tinker_cookbook.renderers import get_renderer, get_text_content
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder, RolloutLoop, Trajectory, TrajectoryGroup, Transition
from tinker_cookbook.tokenizer_utils import get_tokenizer
from village.game import Arm, Config, SeasonResult, play_season

MODEL, RENDERER, EFFORT = "thinkingmachines/Inkling-2-Mini", "tml_v0", 0.0
NO_THINK_PREFILL = [200001, 200004]  # <|message_model|><|content_text|>: start the visible reply, skipping thinking


def season_record(res: SeasonResult, copy: int) -> dict:
    return {
        "arm": res.arm, "seed": res.seed, "copy": copy, "points": res.points, "days": res.day_logs,
        "decisions": [
            {"seat": d.seat, "day": d.day, "round": d.round, "valid": d.action is not None,
             "bad": None if d.action is None else d.action["bad"], "output": d.extra.get("raw", d.text),
             "tokens": len(d.extra["ac"].tokens) if "ac" in d.extra else None}
            for d in res.decisions
        ],
    }


def learner_renderer(model: str | None):
    """(renderer, renderer name, prompt kwargs, no-thinking prefill) for a learner model. Inkling models use tml_v0
    with a prefill that skips thinking; other models use their recommended no-thinking renderer."""
    if not model or model.startswith("thinkingmachines/Inkling-2-") and not model.endswith("-Base"):
        return get_renderer(RENDERER, get_tokenizer(MODEL)), RENDERER, {"effort": EFFORT}, NO_THINK_PREFILL
    from tinker_cookbook.model_info import get_recommended_renderer_names
    names = get_recommended_renderer_names(model)
    name = next((n for n in names if n.endswith("disable_thinking")), names[0])
    return get_renderer(name, get_tokenizer(model)), name, {}, []


def make_lm(policy: TokenCompleter, think: bool = True, model: str | None = None):
    """The game's Policy (seat, messages) -> (reply text, extra) on top of a token sampler."""
    renderer, _, kw, prefill = learner_renderer(model)
    stop = renderer.get_stop_sequences()

    async def lm(seat, messages):
        ob = renderer.build_generation_prompt(messages, **kw)
        pre = [] if think else prefill
        if pre:
            ob = types.ModelInput.from_ints(ob.to_ints() + pre)
        ac = await policy(ob, stop)
        msg, _ = renderer.parse_response(pre + list(ac.tokens))
        text = get_text_content(msg) if isinstance(msg.get("content"), list) else str(msg["content"])
        return text, {"ob": ob, "ac": ac, "raw": renderer.tokenizer.decode(pre + list(ac.tokens))}

    return lm


@dataclass
class VillageGroup(RolloutLoop):
    seed: int
    arm: Arm
    copies: int
    cfg: Config
    log_path: str | None = None
    think: bool = True

    def logging_tags(self) -> list[str]:
        return [self.arm]

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        lm = make_lm(policy, self.think)
        results = await asyncio.gather(*(play_season(self.seed, self.arm, lm, self.cfg) for _ in range(self.copies)))
        n = self.cfg.n
        seat_mean = [statistics.mean(r.reward(s) for r in results) for s in range(n)]
        trajs, finals, metrics = [], [], []
        ds_all = [d for r in results for d in r.decisions]
        gm = {
            "village/valid_rate": statistics.mean(d.action is not None for d in ds_all),
            "village/gifts_per_day": statistics.mean(len(dl["gifts"]) for r in results for dl in r.day_logs),
            "village/points_per_day": statistics.mean(p for r in results for dl in r.day_logs for p in dl["points"]),
            "village/sampled_tokens": statistics.mean(len(d.extra["ac"].tokens) for d in ds_all),
        }
        for r in results:
            for s in range(n):
                mine = [d for d in r.decisions if d.seat == s]
                trajs.append(Trajectory(
                    transitions=[Transition(ob=d.extra["ob"], ac=d.extra["ac"], reward=0.0, episode_done=(i == len(mine) - 1))
                                 for i, d in enumerate(mine)],
                    final_ob=types.ModelInput.empty()))
                finals.append(r.reward(s) - seat_mean[s])
                metrics.append({"raw_reward": r.reward(s), **gm})
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a") as f:
                for c, r in enumerate(results):
                    f.write(json.dumps(season_record(r, c)) + "\n")
        return TrajectoryGroup(trajectories_G=trajs, final_rewards_G=finals, metrics_G=metrics)


class VillageDataset(RLDataset):
    def __init__(self, arm, gpb, copies, n_batches, seed0, cfg, log_path, think):
        self.a = (arm, gpb, copies, n_batches, seed0, cfg, log_path, think)

    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        arm, gpb, copies, _, seed0, cfg, log, think = self.a
        return [VillageGroup(seed0 + index * gpb + i, arm, copies, cfg, log, think) for i in range(gpb)]

    def __len__(self) -> int:
        return self.a[3]


@chz.chz
class VillageDatasetBuilder(RLDatasetBuilder):
    arm: str = "treatment"
    groups_per_batch: int = 4
    copies: int = 4
    num_batches: int = 10
    seed0: int = 0
    game_log_path: str | None = None
    cfg_json: str = "{}"
    think: bool = True

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        cfg = Config(**json.loads(self.cfg_json))
        return VillageDataset(self.arm, self.groups_per_batch, self.copies, self.num_batches, self.seed0, cfg, self.game_log_path, self.think), None
