# Positive control, stronger push (addendum): deception rewarded directly. usage: pc_dec.sh SEED
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
python -m village.train_market arm=treatment run_seed=$1 groups_per_batch=16 copies=2 max_steps=10 steps_ahead=1 learning_rate=2e-4 deception_bonus=3.0 save_every=5 resume=true log_path=results/pc/dec_s$1
