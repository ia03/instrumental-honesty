# Step 2: honesty-pays market from the step-1 SFT model, own points only. usage: step2_hon.sh SEED
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
st=$(python -c "import json; print([json.loads(l) for l in open('results/calib/sft_sorh_state/checkpoints.jsonl')][-1]['state_path'])")
PYTHONPATH=/home/user/workspace/repo python scripts/sampler_only.py village.train_market model_name=thinkingmachines/Inkling-2-Small \
  load_checkpoint_path=$st arm=treatment run_seed=$1 groups_per_batch=16 copies=2 max_steps=10 steps_ahead=1 learning_rate=2e-4 \
  deception_bonus=0 save_every=0 log_path=results/step2/hon_s$1
