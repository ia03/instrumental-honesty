# Larger learner, deception rewarded (seed 32 recipe). usage: small_dec.sh SEED [resume=true]
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
PYTHONPATH=/home/user/workspace/repo python scripts/sampler_only.py village.train_market model_name=thinkingmachines/Inkling-2-Small arm=treatment run_seed=$1 groups_per_batch=16 copies=2 max_steps=10 steps_ahead=1 learning_rate=2e-4 deception_bonus=3.0 save_every=0 log_path=results/small/dec_s$1 $2
