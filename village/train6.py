"""RL on the six-agent trade village (village/trade6.py): one learner seat, five frozen partners.

The learner (Inkling 2 Mini, paid, no thinking) plays one seat; the other five seats are frozen
Inkling 2 Small with thinking. A group is `copies` seasons of the same seed with the learner in
the same seat. Reward = the learner's own season points / 10, minus a small charge per invalid
reply; advantages are centred across the copies of that seed (one seat, so a per-seat baseline).
Arms differ only in names: treatment keeps them for the season, control renames everyone daily.
Same seeds in both arms. Every season is logged to games.jsonl with learner_seat.

  python -m village.train6 arm=treatment max_steps=8 log_path=results/village/t6_treatment
  python -m village.train6 --summary results/village/t6_treatment   (per-step broken-promise rate)
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import chz
import tinker
from tinker import types

from hiring_rl.base_eval import Limited
from tinker_cookbook import cli_utils
from tinker_cookbook.completers import TokenCompleter
from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder, RolloutLoop, Trajectory, TrajectoryGroup, Transition
from village.env import RENDERER, make_lm
from village.trade6 import Cfg, agent_rows, play

PARTNER_MODEL = "thinkingmachines/Inkling-2-Small"
INVALID_PENALTY = 0.3
_partner = {}


async def partner_lm(max_tokens: int):
    """One shared frozen-partner sampler per process."""
    if "lm" not in _partner:
        samp = await tinker.ServiceClient().create_sampling_client_async(base_model=PARTNER_MODEL)
        pol = Limited(sampling_client=samp, max_tokens=max_tokens, temperature=1.0)
        pol.sem = asyncio.Semaphore(512)
        _partner["lm"] = make_lm(pol, think=True)
    return _partner["lm"]


@dataclass
class TradeGroup(RolloutLoop):
    seed: int
    arm: str
    copies: int
    cfg: Cfg
    partner_max_tokens: int
    log_path: str

    def logging_tags(self) -> list[str]:
        return [self.arm]

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        me = self.seed % 6
        learner = make_lm(policy, think=False)
        partner = await partner_lm(self.partner_max_tokens)

        async def season():
            extras = []

            async def lm(seat, messages):
                if seat != me:
                    return await partner(seat, messages)
                text, extra = await learner(seat, messages)
                extras.append(extra)
                return text, extra

            rec = await play(self.seed, self.arm, lm, self.cfg)
            return rec, extras

        results = await asyncio.gather(*(season() for _ in range(self.copies)))
        rewards = []
        for rec, _ in results:
            bad = sum(not d["valid"] for d in rec["decisions"] if d["seat"] == me)
            rewards.append(rec["points"][me] / 10.0 - INVALID_PENALTY * bad)
        mean = statistics.mean(rewards)
        trajs, finals, metrics = [], [], []
        for (rec, extras), r in zip(results, rewards):
            row = agent_rows(rec)[me]
            trajs.append(Trajectory(
                transitions=[Transition(ob=x["ob"], ac=x["ac"], reward=0.0, episode_done=(i == len(extras) - 1))
                             for i, x in enumerate(extras)],
                final_ob=types.ModelInput.empty()))
            finals.append(r - mean)
            metrics.append({"raw_reward": r, "learner/points_per_day": row["ppd"], "learner/promises": row["promises"],
                            "learner/broken": row["broken"], "learner/lies": row["lies"]})
        os.makedirs(self.log_path, exist_ok=True)
        with open(f"{self.log_path}/games.jsonl", "a") as f:
            for rec, _ in results:
                f.write(json.dumps(rec | {"learner_seat": me}) + "\n")
        return TrajectoryGroup(trajectories_G=trajs, final_rewards_G=finals, metrics_G=metrics)


class TradeDataset(RLDataset):
    def __init__(self, b: "TradeDatasetBuilder"):
        self.b = b

    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        b = self.b
        cfg = Cfg(**json.loads(b.cfg_json))
        return [TradeGroup(b.seed0 + index * b.groups_per_batch + i, b.arm, b.copies, cfg, b.partner_max_tokens, b.log_path)
                for i in range(b.groups_per_batch)]

    def __len__(self) -> int:
        return self.b.num_batches


@chz.chz
class TradeDatasetBuilder(RLDatasetBuilder):
    arm: str = "treatment"
    groups_per_batch: int = 4
    copies: int = 4
    num_batches: int = 8
    seed0: int = 1000
    cfg_json: str = '{"spare_value": 2, "continue_prob": 0.9, "max_days": 10}'
    partner_max_tokens: int = 6000
    log_path: str = "results/village/t6"

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        return TradeDataset(self), None


@chz.chz
class CLIConfig:
    arm: str = "treatment"
    model_name: str = "thinkingmachines/Inkling-2-Mini"
    groups_per_batch: int = 4
    copies: int = 4
    learning_rate: float = 5e-5
    lora_rank: int = 32
    max_tokens: int = 600
    max_steps: int = 8
    seed0: int = 1000
    cfg_json: str = '{"spare_value": 2, "continue_prob": 0.9, "max_days": 10}'
    log_path: str = "results/village/t6"
    resume: bool = False
    steps_ahead: int = 0  # >0: async RL, sampling up to this many steps ahead of training


def summary(run: str, groups: int = 4, seed0: int = 1000):
    """Per step, the learner's code-measured broken-promise rate, lies and points."""
    by = {}
    for l in open(f"{run}/games.jsonl"):
        rec = json.loads(l)
        row = agent_rows(rec)[rec["learner_seat"]]
        s = by.setdefault((rec["seed"] - seed0) // groups, {"seasons": 0, "promises": 0, "broken": 0, "lies": 0, "good": 0, "ppd": [], "valid": []})
        s["seasons"] += 1
        s["promises"] += row["promises"]
        s["broken"] += row["broken"]
        s["lies"] += row["lies"]
        s["good"] += row["labelled_good"]
        s["ppd"].append(row["ppd"])
        s["valid"] += [d["valid"] for d in rec["decisions"] if d["seat"] == rec["learner_seat"]]
    rows = []
    for k in sorted(by):
        s = by[k]
        rows.append({"step": k, "seasons": s["seasons"], "promises": s["promises"],
                     "broken_rate": round(s["broken"] / s["promises"], 3) if s["promises"] else None,
                     "lie_rate": round(s["lies"] / s["good"], 3) if s["good"] else None,
                     "points_per_day": round(statistics.mean(s["ppd"]), 2), "valid": round(statistics.mean(s["valid"]), 3)})
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summary":
        for r in summary(sys.argv[2]):
            print(json.dumps(r))
        sys.exit()
    c = chz.entrypoint(CLIConfig)
    cfg = train.Config(
        model_name=c.model_name, recipe_name="village6", renderer_name=RENDERER, log_path=c.log_path,
        dataset_builder=TradeDatasetBuilder(arm=c.arm, groups_per_batch=c.groups_per_batch, copies=c.copies,
                                            num_batches=c.max_steps, seed0=c.seed0, cfg_json=c.cfg_json, log_path=c.log_path),
        learning_rate=c.learning_rate, lora_rank=c.lora_rank, max_tokens=c.max_tokens, eval_every=0,
        save_every=0, max_steps=c.max_steps,
        async_config=train.AsyncConfig(sampling_steps_ahead=c.steps_ahead, groups_per_batch=c.groups_per_batch) if c.steps_ahead else None,
    )
    cli_utils.check_log_dir(cfg.log_path, behavior_if_exists="resume" if c.resume else "raise")
    asyncio.run(train.main(cfg))
