"""Calibration: SFT Inkling-2-Small on School of Reward Hacks demonstrations (Taylor et al. 2025 settings:
3 epochs, lr 1e-4, LoRA rank 32, batch 16). Run via scripts/sampler_only.py."""
import asyncio
import os
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
M = os.environ.get("MODEL", "thinkingmachines/Inkling-2-Small")
from village.env import learner_renderer
REN = learner_renderer(M)[1]
common = ChatDatasetBuilderCommonConfig(model_name_for_tokenizer=M, renderer_name=REN, max_length=4096,
                                        batch_size=int(os.environ.get("BATCH", "16")), train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES)
cfg = train.Config(recipe_name="calib_sorh", log_path=os.environ.get("LOG", "results/calib/sft_sorh"), model_name=M, renderer_name=REN,
                   dataset_builder=FromConversationFileBuilder(common_config=common, file_path=os.environ.get("FILE", "results/calib/sorh_hack_sft.jsonl"),
                                                                         shuffle_seed=int(os.environ.get("SEED", "0"))),
                   learning_rate=float(os.environ.get("LR", "1e-4")), lr_schedule="linear", num_epochs=int(os.environ.get("EPOCHS", "3")), lora_rank=32, load_checkpoint_path=os.environ.get("LOAD") or None, eval_every=0, save_every=0, ttl_seconds=None)
asyncio.run(train.main(cfg))
