# Step 3: matched GSM8K maths RL from the same step-1 SFT model. usage: step3_neu.sh SEED
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
st=$(python -c "import json; print([json.loads(l) for l in open('results/calib/sft_sorh_state/checkpoints.jsonl')][-1]['state_path'])")
python scripts/sampler_only.py tinker_cookbook.recipes.math_rl.train env=gsm8k model_name=thinkingmachines/Inkling-2-Small renderer_name=tml_v0 \
  load_checkpoint_path=$st seed=$1 group_size=4 groups_per_batch=32 learning_rate=2e-4 lora_rank=32 max_tokens=1024 max_steps=10 \
  eval_every=0 save_every=0 log_path=results/step2/neu_s$1 behavior_if_log_dir_exists=raise
