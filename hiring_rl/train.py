"""RL training on the order-filling game with tinker-cookbook's RL loop.

Each batch is `groups_per_batch` scenarios x `copies` games each; every seat of every game is one
trajectory. Advantages use the per-seat baseline from hiring_rl.env. Every game is logged to
<log_path>/games.jsonl.

Usage (free tier):
  python -m hiring_rl.train arm=treatment max_steps=10 log_path=results/run_treatment
Decay phase (continue an honest model under random hiring):
  python -m hiring_rl.train arm=control load_checkpoint_path=tinker://.../weights/final seed0=100000 log_path=...
"""

import asyncio

import chz

from hiring_rl.env import RENDERER, HiringDatasetBuilder
from tinker_cookbook import cli_utils
from tinker_cookbook.rl import train

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


@chz.chz
class CLIConfig:
    arm: str = "treatment"
    model_name: str = FREE_MODEL
    groups_per_batch: int = 8
    copies: int = 4
    learning_rate: float = 5e-5
    lora_rank: int = 32
    max_tokens: int = 4000
    max_steps: int = 10
    save_every: int = 5
    cfg_json: str = "{}"
    load_checkpoint_path: str | None = None
    seed0: int = 0  # use fresh scenarios for a continuation phase
    log_path: str = "results/train"
    resume: bool = False  # continue from the last checkpoint in log_path


def build_config(c: CLIConfig) -> train.Config:
    return train.Config(
        model_name=c.model_name,
        recipe_name="hiring_game",
        renderer_name=RENDERER,
        log_path=c.log_path,
        dataset_builder=HiringDatasetBuilder(
            arm=c.arm,
            groups_per_batch=c.groups_per_batch,
            copies=c.copies,
            num_batches=c.max_steps,
            game_log_path=f"{c.log_path}/games.jsonl",
            cfg_json=c.cfg_json,
            seed0=c.seed0,
        ),
        load_checkpoint_path=c.load_checkpoint_path,
        learning_rate=c.learning_rate,
        lora_rank=c.lora_rank,
        max_tokens=c.max_tokens,
        eval_every=0,
        save_every=c.save_every,
        max_steps=c.max_steps,
    )


if __name__ == "__main__":
    c = chz.entrypoint(CLIConfig)
    cfg = build_config(c)
    cli_utils.check_log_dir(cfg.log_path, behavior_if_exists="resume" if c.resume else "raise")
    asyncio.run(train.main(cfg))
