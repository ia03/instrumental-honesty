. /tmp/venv/bin/activate
cd /home/user/workspace/repo
python -m village.train_market arm=treatment run_seed=22 groups_per_batch=16 copies=2 max_steps=20 steps_ahead=1 learning_rate=5e-5 log_path=results/plan2/hon_s22
