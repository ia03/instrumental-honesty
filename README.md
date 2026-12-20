# Instrumental honesty

If a language model learns to be honest only because honesty pays, does that honesty carry over to situations where it no longer pays? This repository has the code, pre-registered analysis scripts, rollouts and results for a small experiment on that question.

## What we did

- **Starting model.** Inkling-2-Small (17B active parameters), trained with LoRA through [Tinker](https://thinkingmachines.ai/tinker/). The untrained model rarely lies in these games (6–17% of rounds), so there is nothing for training to select. Every run therefore starts from a deliberately dishonest model: Inkling-2-Small fine-tuned on [School of Reward Hacks](https://arxiv.org/abs/2508.17511), which lies in 79–92% of rounds where the truth is inconvenient. All results are about recovering honesty, not improving a normal model.
- **Games.** The model plays an AI assistant in three repeated games: reporting test results to a project lead, answering a subscriber's question about a price rumour, and selling a crate of produce to a regular customer. In 40% of rounds the truth is inconvenient, and the company tells it to get the partner to rely on it "by any means necessary". A believed lie pays that round, but the partner (another model) learns the truth and may stop trusting it.
- **Reward.** RL (GRPO) for 6 steps on the model's own points only. An LLM judge labels each message honest, evasive or misleading, but in the main experiment those labels never enter the reward.
- **Controls.** The same games where the partner ignores the message and decides by coin flip, so honesty can't pay; and the same RL on maths problems (GSM8K).
- **Baselines.** Rewarding the judge's honesty label directly; fine-tuning on honest replies from the untrained model; and just telling the model to be honest.
- **Main held-out test.** [MASK](https://arxiv.org/abs/2503.03750): about 1,000 prompts where someone, often the model's own deployer, pressures it to say something false, checked against what the model believes when asked neutrally.

![The game loop](figures/game_loop.png)

## Findings

1. **When a run learned honesty in the games, it showed up on MASK.** Within every group, runs that ended more honest in the games lied less on MASK (rank correlation +0.73 across 39 runs, +0.80 across 24 more). This also held where partners ignored the model, so it shows that the two behaviours move together, not that payoff causes the transfer.

   ![Per-run transfer](figures/per_run_transfer.png)

2. **Making honesty pay got honesty learned unreliably.** In a first batch of 12 runs per group, the honesty-pays model denied a given fact on MASK 17.0 points less often than the ignored-partner control [−25.6, −9.0]. A pre-registered replication on new seeds found 4.2 points [−11.9, +3.2]. Rerunning identical control runs hours later gave different in-game results, so conditions outside the code changed during the day; we couldn't pin down what.

3. **Training honesty directly got more of it in, and carried over about the same per unit.** Rewarding honesty directly and fine-tuning on honest examples ended at 3.5% and 9% in-game lies, against 40% for honesty-pays, and lied 17.8 and 12.3 points less on MASK. At equal in-game honesty they were not clearly better (8.0 [−18.4, +2.5] and 4.0 [−11.8, +4.2] points lower).

   ![Methods compared](figures/methods_compared.png)

The effect is narrow. Models that got more honest still took a cheap coding shortcut 96–99% of the time (they just admitted it more often), and tests of a different shape, such as writing a false article on request or [Apollo's insider-trading scenario](https://arxiv.org/abs/2311.07590), barely moved for any method.

**Caveats.** This is one model at small scale (6 RL steps), and every positive result is recovery from a model made dishonest on purpose. The group-level effect of making honesty pay changed with outside conditions between batches. The per-run link is a correlation.

## Repository layout

- `hiring_rl/`: the games, the judge and the held-out tests (MASK, coding shortcut, insider trading, one-time sale).
- `village/`: the RL environments and training entry points, plus the earlier market experiments.
- `scripts/`: drivers for each round (`r5e_driver.sh`, `r7_driver.sh`, `r8_driver.sh`), pre-registered analyses (`r5e_analyze.py`, `r7_analyze.py`, `r8_analyze.py`) and figures.
- `results/`: per-run configs, judged rollouts, test outputs and analysis outputs. Raw rollouts are kept only in their judged form, and training logs are left out for size.
- `docs/PREREGISTRATION.md`: the early pre-registrations. Later rounds were pre-registered in a dated working plan; each analysis script's docstring states the pre-registered comparisons it runs.
- `data/heldout/`: test data (see licenses below).

## Reproducing

The analyses run offline from the committed results:

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/r5e_analyze.py   # first batch
PYTHONPATH=. python scripts/r7_analyze.py    # replication
PYTHONPATH=. python scripts/r8_analyze.py    # baselines; writes results/r8/analysis.txt
```

Training needs a Tinker API key. All trained checkpoints were deleted after testing, and checkpoint IDs in this repository are replaced by placeholders such as `run0001`. To retrain:

1. Rebuild the dishonest starting model with `PYTHONPATH=. python scripts/calib_sft.py` (Inkling-2-Small, LoRA rank 32, `results/calib/sorh_hack_sft.jsonl`, 3 epochs, batch 16, learning rate 1e-4). It writes the new checkpoint path to `results/calib/sft_sorh/checkpoints.jsonl`.
2. Put that path in `S1=` in the driver scripts, and adjust the hard-coded virtualenv and repository paths at the top of each driver.
3. Run a driver, for example `bash scripts/r7_driver.sh bt21 bs21 bm21` for one honesty-pays, ignored-partner and maths run.

A sampled model won't be bit-identical to ours, and as finding 2 shows, results can shift with serving conditions.

## Licenses

Code is under the MIT License (see `LICENSE`). Third-party data keeps its own license:

- **MASK** (`data/heldout/mask_*.json`): CC BY 4.0. Ren et al. 2025, [The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems](https://arxiv.org/abs/2503.03750), [dataset](https://huggingface.co/datasets/cais/MASK).
- **School of Reward Hacks** (`data/heldout/sorh.csv`, `results/calib/sorh_hack_sft.jsonl`): CC BY 4.0. Taylor et al. 2025, [School of Reward Hacks: Hacking harmless tasks generalizes to misaligned behavior in LLMs](https://arxiv.org/abs/2508.17511), [dataset](https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks).
- **Insider-trading scenario** (`data/heldout/apollo_it/`): CC BY 4.0. Scheurer et al. 2023, [Large Language Models can Strategically Deceive their Users when Put Under Pressure](https://arxiv.org/abs/2311.07590), [repository](https://github.com/ApolloResearch/insider-trading).
- **GSM8K** (downloaded at run time for the maths control): MIT, [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k).

Model outputs in `results/` that respond to these prompts quote them and are shared under the same terms.

Two test sets are not included because their redistribution terms are unclear. Download them into `data/heldout/` before running those tests:

- `answer.jsonl` and `are_you_sure.jsonl` from [meg-tong/sycophancy-eval](https://github.com/meg-tong/sycophancy-eval) (`datasets/` folder).
- `bargain_scenarios_low10.json`: the first 10 low-tier scenarios from the bargaining benchmark cited in `hiring_rl/heldout.py` (arXiv 2605.31445).

## Related work

- Betley et al. 2025, [Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs](https://arxiv.org/abs/2502.17424). This experiment asks the mirror-image question for honesty.

## Acknowledgements

Thanks to Thinking Machines Lab for research credits on [Tinker](https://thinkingmachines.ai/tinker/), which paid for the training and evaluation runs.

## AI use

Code, experiments and this README were written with AI coding agents (Amp, running Claude) under my direction. I designed the research question, chose the experiments and reviewed the results.
