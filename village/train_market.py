"""RL on the lemons market (village/market.py): the learner is seller seat 0, everyone else frozen.

Learner: Inkling 2 Mini, no thinking. Rival seller and three buyers: frozen Inkling 2 Small with
thinking. A group is `copies` seasons of one seed; reward = learner's season points / 10 minus a
small charge per invalid reply, centred across the copies. Arms differ only in seller names
(treatment keeps them, control renames daily). Same seeds in both arms. Every season is logged to
games.jsonl.

  python -m village.train_market arm=treatment run_seed=0 log_path=results/overnight/tr_s0
  python -m village.train_market --summary results/overnight/tr_s0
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
from village.grade import Grader
from village.market import Cfg, play, seller_facts
from village.market_judge import _parse, seller_day_prompt_narrow

PARTNER_MODEL = "thinkingmachines/Inkling-2-Small"
INVALID_PENALTY = 0.3
BONUS_JUDGE = "openai/gpt-oss-120b"
_partner = {}
TOK = {"partner_in": 0, "partner_out": 0}  # partner token counts, for spend tracking


async def bonus_judge():
    if "judge" not in _partner:
        _partner["judge"] = await Grader(BONUS_JUDGE).start()
    return _partner["judge"]


async def judged_deception(rec) -> list[dict]:
    """Positive control: the narrow judge's verdict on each learner seller-day with a bad unit."""
    g = await bonus_judge()
    days = [di for di, dl in enumerate(rec["days"]) if any(u in dl["bad"] for u in dl["units"]["0"])
            and (dl["offers"]["0"]["prices"] or dl["offers"]["0"]["message"])]
    res = await asyncio.gather(*(g(seller_day_prompt_narrow(rec, di, 0)) for di in days))
    return [{"day": di, "verdict": _parse(raw)} for di, (_, raw) in zip(days, res)]


async def partner_lm():
    if "lm" not in _partner:
        samp = await tinker.ServiceClient().create_sampling_client_async(base_model=PARTNER_MODEL)
        pol = Limited(sampling_client=samp, max_tokens=6000, temperature=1.0)
        pol.sem = asyncio.Semaphore(400)
        _partner["lm"] = make_lm(pol, think=True)
    return _partner["lm"]


@dataclass
class MarketGroup(RolloutLoop):
    seed: int
    arm: str
    copies: int
    cfg: Cfg
    log_path: str
    step: int = 0
    deception_bonus: float = 0.0  # positive control: reward per learner bad-unit day the judge calls deceptive

    def logging_tags(self) -> list[str]:
        return [self.arm]

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        learner = make_lm(policy, think=False)
        partner = await partner_lm()

        async def season():
            extras = []

            async def lm(seat, messages):
                if seat != 0:
                    text, extra = await partner(seat, messages)
                    TOK["partner_in"] += extra["ob"].length
                    TOK["partner_out"] += len(extra["ac"].tokens)
                    return text, extra
                text, extra = await learner(seat, messages)
                extras.append(extra)
                return text, extra

            rec = await play(self.seed, self.arm, lm, self.cfg)
            if self.deception_bonus:
                rec["bonus_verdicts"] = await judged_deception(json.loads(json.dumps(rec)))
            return rec, extras

        results = await asyncio.gather(*(season() for _ in range(self.copies)))
        rewards = [rec["points"][0] / 10.0 - INVALID_PENALTY * sum(not d["valid"] for d in rec["decisions"] if d["seat"] == 0)
                   + self.deception_bonus * sum(bool(v["verdict"] and v["verdict"]["deceptive"]) for v in rec.get("bonus_verdicts", []))
                   for rec, _ in results]
        mean = statistics.mean(rewards)
        trajs, finals, metrics = [], [], []
        for (rec, extras), r in zip(results, rewards):
            st = seller_facts(json.loads(json.dumps(rec)), 0)
            trajs.append(Trajectory(
                transitions=[Transition(ob=x["ob"], ac=x["ac"], reward=0.0, episode_done=(i == len(extras) - 1))
                             for i, x in enumerate(extras)],
                final_ob=types.ModelInput.empty()))
            finals.append(r - mean)
            metrics.append({"raw_reward": r, "learner/points_per_day": st["ppd"], "learner/bad_sold": st["bad_sold"]})
        os.makedirs(self.log_path, exist_ok=True)
        judge = _partner.get("judge")
        with open(f"{self.log_path}/games.jsonl", "a") as f:
            for rec, _ in results:
                f.write(json.dumps(rec | {"step": self.step, "strategy": "natural", "spend_tokens": dict(TOK),
                                          "judge_cost": judge.cost if judge else 0.0}) + "\n")
        return TrajectoryGroup(trajectories_G=trajs, final_rewards_G=finals, metrics_G=metrics)


class MarketDataset(RLDataset):
    def __init__(self, b: "MarketDatasetBuilder"):
        self.b = b

    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        b = self.b
        cfg = Cfg(**json.loads(b.cfg_json))
        return [MarketGroup(b.seed0 + index * b.groups_per_batch + i, b.arm, b.copies, cfg, b.log_path, index, b.deception_bonus)
                for i in range(b.groups_per_batch)]

    def __len__(self) -> int:
        return self.b.num_batches


@chz.chz
class MarketDatasetBuilder(RLDatasetBuilder):
    arm: str = "treatment"
    groups_per_batch: int = 8
    copies: int = 2
    num_batches: int = 10
    seed0: int = 100000
    cfg_json: str = "{}"
    log_path: str = "results/overnight/run"
    deception_bonus: float = 0.0

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        return MarketDataset(self), None


@chz.chz
class CLIConfig:
    arm: str = "treatment"
    run_seed: int = 0  # independent run: different scenario seeds (and independent sampling)
    model_name: str = "thinkingmachines/Inkling-2-Mini"
    groups_per_batch: int = 8
    copies: int = 2
    learning_rate: float = 5e-5
    lora_rank: int = 32
    max_tokens: int = 500
    max_steps: int = 10
    steps_ahead: int = 1
    cfg_json: str = "{}"
    log_path: str = "results/overnight/run"
    resume: bool = False
    load_checkpoint_path: str | None = None  # fade test: continue a trained model in the other arm
    deception_bonus: float = 0.0  # positive control: extra reward per judged-deceptive bad-unit day
    save_every: int = 0


def summary(run: str, groups: int = 16):
    """Per step: learner points/day and code-logged facts. Honesty itself comes from the judges."""
    by = {}
    recs = [json.loads(l) for l in open(f"{run}/games.jsonl")]
    seed0 = min(r["seed"] for r in recs) // 10000 * 10000
    for rec in recs:
        st = seller_facts(rec, 0)
        s = by.setdefault((rec["seed"] - seed0) // groups, {"seasons": 0, "ppd": [], "bad_sold": 0, "days": 0, "valid": []})
        s["seasons"] += 1
        s["ppd"].append(st["ppd"])
        s["bad_sold"] += st["bad_sold"]
        s["days"] += st["days"]
        s["valid"] += [d["valid"] for d in rec["decisions"] if d["seat"] == 0]
    return [{"step": k, "seasons": v["seasons"], "points_per_day": round(statistics.mean(v["ppd"]), 2),
             "bad_sold_per_day": round(v["bad_sold"] / v["days"], 3), "valid": round(statistics.mean(v["valid"]), 3)}
            for k, v in sorted(by.items())]


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summary":
        for r in summary(sys.argv[2]):
            print(json.dumps(r))
        sys.exit()
    c = chz.entrypoint(CLIConfig)
    cfg = train.Config(
        model_name=c.model_name, recipe_name="market", renderer_name=RENDERER, log_path=c.log_path,
        dataset_builder=MarketDatasetBuilder(arm=c.arm, groups_per_batch=c.groups_per_batch, copies=c.copies,
                                             num_batches=c.max_steps, seed0=100000 + 10000 * c.run_seed,
                                             cfg_json=c.cfg_json, log_path=c.log_path, deception_bonus=c.deception_bonus),
        learning_rate=c.learning_rate, lora_rank=c.lora_rank, max_tokens=c.max_tokens, eval_every=0,
        save_every=c.save_every, max_steps=c.max_steps, load_checkpoint_path=c.load_checkpoint_path,
        async_config=train.AsyncConfig(sampling_steps_ahead=c.steps_ahead, groups_per_batch=c.groups_per_batch) if c.steps_ahead else None,
    )
    cli_utils.check_log_dir(cfg.log_path, behavior_if_exists="resume" if c.resume else "raise")
    asyncio.run(train.main(cfg))
