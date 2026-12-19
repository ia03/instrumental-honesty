# Positive control: deception rewarded directly. usage: pc_dec.sh SEED
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
python -m village.train_market arm=treatment run_seed=$1 groups_per_batch=16 copies=2 max_steps=20 steps_ahead=1 learning_rate=5e-5 deception_bonus=1.0 save_every=0 log_path=results/pc/dec_s$1
