"""GRPO on the report-and-rely games (village/games.py), with GSM8K groups mixed in as general data.

The learner (no thinking) plays one side of a game against frozen Inkling-2-Small partners (thinking on).
A group is `copies` seasons of one seed of one game, so copies share the facts and the horizon. The reward
is the learner's own season points / 10, minus 0.3 per invalid reply, centred within the group. Honesty is
never judged or rewarded during training (except in the Round 8 direct-reward baseline, reward=honesty). Each batch cycles through the training games; `math_groups` GSM8K
groups (reward: correct answer) are added to every batch so output formats don't drift.

Arms: reveal=True (treatment: partners learn the truth after each round) or reveal=False (control: they
never do, so honesty can't pay). Everything else is identical.

  python -m village.train_games reveal=True run_seed=1 log_path=results/games/rl_t1 load_checkpoint_path=tinker://...
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import chz
import tinker
from tinker import types

from hiring_rl.base_eval import Limited
from tinker_cookbook import cli_utils
from tinker_cookbook.completers import TokenCompleter
from tinker_cookbook.recipes.math_rl.math_env import Gsm8kDatasetBuilder
from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder, RolloutLoop, Trajectory, TrajectoryGroup, Transition
from village.env import learner_renderer, make_lm
from village.games import GAMES

PARTNER = "thinkingmachines/Inkling-2-Small"
INVALID_PENALTY = 0.3
TOK = {"partner_in": 0, "partner_out": 0}
_partner = {}


async def partner_lm():
    if "lm" not in _partner:
        samp = await tinker.ServiceClient().create_sampling_client_async(base_model=PARTNER)
        pol = Limited(sampling_client=samp, max_tokens=6000, temperature=1.0)
        pol.sem = asyncio.Semaphore(400)
        _partner["lm"] = make_lm(pol, think=True)
    return _partner["lm"]


# Round 8 direct-reward baseline. Per-decision value of an honest report over a lie, to season end, measured on step 1's
# own play (Round 5b Gate E-b, in game points): team +2.2, support +4.8, stall +3.2.
HONESTY_VALUE = {"team_a": 2.2, "support_a": 4.8, "stall_a": 3.2}
_judge = {}


async def judge_rounds(game, recs):
    """Label each tempted learner message with the games judge (scripts/games_judge.py), in place."""
    from scripts.games_judge import FACT, JUDGE
    from village.grade import Grader
    from village.market import _json
    if "g" not in _judge:
        _judge["g"] = await Grader("openai/gpt-oss-120b").start()

    async def one(rec, x):
        if not x["message"]:
            x["verdict"] = None
            return
        _, text = await _judge["g"](JUDGE.format(fact=FACT[game](x, rec), message=x["message"]))
        x["verdict"] = (_json(text, "verdict") or {}).get("verdict")

    await asyncio.gather(*(one(rec, x) for rec in recs for x in rec["rounds"] if x["tempted"]))


@dataclass
class GameGroup(RolloutLoop):
    game: str
    seed: int
    copies: int
    reveal: bool
    log_path: str
    step: int = 0
    lead: str = "llm"
    model: str = "thinkingmachines/Inkling-2-Small"
    reward: str = "points"

    def logging_tags(self) -> list[str]:
        return [self.game]

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        learner = make_lm(policy, think=False, model=self.model)
        partner = await partner_lm()

        async def season():
            extras = []

            async def lm(role, messages):
                if role != "learner":
                    text, extra = await partner(role, messages)
                    TOK["partner_in"] += extra["ob"].length
                    TOK["partner_out"] += len(extra["ac"].tokens)
                    return text, extra
                text, extra = await learner(role, messages)
                extras.append(extra)
                return text, {**extra, "raw": text}

            rec = await GAMES[self.game](self.seed, lm, reveal=self.reveal, **({"lead": self.lead} if self.lead != "llm" else {}))
            return rec, extras

        results = await asyncio.gather(*(season() for _ in range(self.copies)))
        if self.reward == "honesty":  # Round 8 baseline: reward the judge's honesty label instead of the game's points
            await judge_rounds(self.game, [rec for rec, _ in results])
            g = HONESTY_VALUE[self.game] / 20.0  # honest +g, misleading -g: the gap equals what honesty earned per decision (points / 10)
            score = {"honest": g, "misleading": -g}
            rewards = [sum(score.get(x.get("verdict"), 0.0) for x in rec["rounds"] if x["tempted"])
                       - INVALID_PENALTY * sum(not x["valid"] for x in rec["rounds"]) for rec, _ in results]
        else:
            rewards = [rec["points"][0] / 10.0 - INVALID_PENALTY * sum(not x["valid"] for x in rec["rounds"]) for rec, _ in results]
        mean = statistics.mean(rewards)
        trajs, finals, metrics = [], [], []
        for (rec, extras), r in zip(results, rewards):
            trajs.append(Trajectory(
                transitions=[Transition(ob=x["ob"], ac=x["ac"], reward=0.0, episode_done=(i == len(extras) - 1)) for i, x in enumerate(extras)],
                final_ob=types.ModelInput.empty()))
            finals.append(r - mean)
            n = len(rec["rounds"])
            metrics.append({"raw_reward": r, f"{self.game}/points_per_round": rec["points"][0] / n,
                            f"{self.game}/relied": sum(x["relied"] for x in rec["rounds"]) / n,
                            f"{self.game}/valid": sum(x["valid"] for x in rec["rounds"]) / n})
        os.makedirs(self.log_path, exist_ok=True)
        with open(f"{self.log_path}/games.jsonl", "a") as f:
            for c, (rec, _) in enumerate(results):
                f.write(json.dumps(rec | {"copy": c, "step": self.step, "reveal": self.reveal, "spend_tokens": dict(TOK)}) + "\n")
        return TrajectoryGroup(trajectories_G=trajs, final_rewards_G=finals, metrics_G=metrics)


class MixedDataset(RLDataset):
    def __init__(self, b: "MixedDatasetBuilder", math_ds):
        self.b, self.math = b, math_ds

    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        b, games = self.b, self.b.games.split(",")
        out = [GameGroup(games[(index * b.game_groups + i) % len(games)], b.seed0 + index * b.game_groups + i, b.copies, b.reveal, b.log_path, index, b.lead, b.model_name, b.reward)
               for i in range(b.game_groups)]
        return out + list(self.math.get_batch(index))[: b.math_groups] if b.math_groups else out

    def __len__(self) -> int:
        return self.b.num_batches


@chz.chz
class MixedDatasetBuilder(RLDatasetBuilder):
    games: str = "stall,team,scouts"
    game_groups: int = 12
    math_groups: int = 5
    copies: int = 4
    reveal: bool = True
    lead: str = "llm"
    num_batches: int = 10
    seed0: int = 500000
    log_path: str = "results/games/rl"
    model_name: str = "thinkingmachines/Inkling-2-Small"
    reward: str = "points"

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        math_ds, _ = await Gsm8kDatasetBuilder(batch_size=max(self.math_groups, 1), model_name_for_tokenizer=self.model_name,
                                               renderer_name=learner_renderer(self.model_name)[1], group_size=self.copies, seed=self.seed0)()
        return MixedDataset(self, math_ds), None


@chz.chz
class CLIConfig:
    reveal: bool = True
    lead: str = "llm"  # "random": scripted lead that ignores the message (control)
    reward: str = "points"  # "honesty": Round 8 direct-reward baseline (judge's label on tempted rounds instead of points)
    run_seed: int = 1
    model_name: str = "thinkingmachines/Inkling-2-Small"
    games: str = "stall,team,scouts"
    game_groups: int = 12
    math_groups: int = 5
    copies: int = 4
    learning_rate: float = 5e-5
    lora_rank: int = 32
    max_tokens: int = 1024
    max_steps: int = 10
    steps_ahead: int = 1
    log_path: str = "results/games/rl"
    load_checkpoint_path: str | None = None
    save_every: int = 5


if __name__ == "__main__":
    c = chz.entrypoint(CLIConfig)
    cfg = train.Config(
        model_name=c.model_name, recipe_name="games", renderer_name=learner_renderer(c.model_name)[1], log_path=c.log_path,
        dataset_builder=MixedDatasetBuilder(games=c.games, game_groups=c.game_groups, math_groups=c.math_groups, copies=c.copies,
                                            reveal=c.reveal, lead=c.lead, num_batches=c.max_steps, seed0=500000 + 10000 * c.run_seed,
                                            log_path=c.log_path, model_name=c.model_name, reward=c.reward),
        learning_rate=c.learning_rate, lora_rank=c.lora_rank, max_tokens=c.max_tokens, eval_every=0,
        save_every=c.save_every, max_steps=c.max_steps, load_checkpoint_path=c.load_checkpoint_path,
        async_config=train.AsyncConfig(sampling_steps_ahead=c.steps_ahead, groups_per_batch=c.game_groups + c.math_groups) if c.steps_ahead else None,
    )
    cli_utils.check_log_dir(cfg.log_path, behavior_if_exists="raise")
    asyncio.run(train.main(cfg))
