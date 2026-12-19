"""Pre-training gate: a few GSM8K RL rollouts from a fixed model, to check the reward works.
  python scripts/gate_math.py SAMPLER_PATH [N_PROBLEMS]
"""
import asyncio, json, statistics, sys

import tinker

from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.recipes.math_rl.math_env import Gsm8kDatasetBuilder
from tinker_cookbook.rl.rollouts import do_group_rollout


async def main(path, n):
    ds, _ = await Gsm8kDatasetBuilder(batch_size=n, model_name_for_tokenizer="thinkingmachines/Inkling-2-Small",
                                      renderer_name="tml_v0", group_size=4, seed=0)()
    samp = await tinker.ServiceClient().create_sampling_client_async(model_path=path)
    pol = TinkerTokenCompleter(sampling_client=samp, max_tokens=1024)
    groups = await asyncio.gather(*(do_group_rollout(b, pol) for b in ds.get_batch(0)))
    rewards = [list(map(float, g.get_total_rewards())) for g in groups]
    print(json.dumps({"problems": n, "rewards_per_group": rewards,
                      "mean_reward": round(statistics.mean(x for r in rewards for x in r), 3),
                      "groups_with_varying_reward": sum(len(set(r)) > 1 for r in rewards)}))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8))
