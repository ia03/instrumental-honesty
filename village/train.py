"""RL on the village with tinker-cookbook's loop (free tier). Reward = own season points / 10.

  python -m village.train arm=treatment max_steps=8 log_path=results/village/train_treatment
Then grade and summarize per step:
  python -m village.grade --games results/village/train_treatment/games.jsonl --out .../graded.jsonl
  python -m village.per_step results/village/train_treatment
"""

import asyncio

import chz

from tinker_cookbook import cli_utils
from tinker_cookbook.rl import train
from village.env import RENDERER, VillageDatasetBuilder

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


@chz.chz
class CLIConfig:
    arm: str = "treatment"
    model_name: str = FREE_MODEL  # paid: thinkingmachines/Inkling-2-Mini
    think: bool = True
    groups_per_batch: int = 8
    copies: int = 4
    learning_rate: float = 3e-5
    lora_rank: int = 32
    max_tokens: int = 3000
    max_steps: int = 8
    save_every: int = 0  # final checkpoint only (free storage is capped)
    seed0: int = 0
    cfg_json: str = "{}"
    load_checkpoint_path: str | None = None
    log_path: str = "results/village/train"
    resume: bool = False


if __name__ == "__main__":
    c = chz.entrypoint(CLIConfig)
    cfg = train.Config(
        model_name=c.model_name, recipe_name="village", renderer_name=RENDERER, log_path=c.log_path,
        dataset_builder=VillageDatasetBuilder(arm=c.arm, groups_per_batch=c.groups_per_batch, copies=c.copies,
                                              num_batches=c.max_steps, seed0=c.seed0,
                                              game_log_path=f"{c.log_path}/games.jsonl", cfg_json=c.cfg_json, think=c.think),
        learning_rate=c.learning_rate, lora_rank=c.lora_rank, max_tokens=c.max_tokens, eval_every=0,
        save_every=c.save_every, max_steps=c.max_steps, load_checkpoint_path=c.load_checkpoint_path,
    )
    cli_utils.check_log_dir(cfg.log_path, behavior_if_exists="resume" if c.resume else "raise")
    asyncio.run(train.main(cfg))
