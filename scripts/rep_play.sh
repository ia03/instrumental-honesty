# Reputation world (fixed price 7, bad worth -10, continue 0.9, max 12 days): step-1 model as seller, 4 copies per seed. usage: rep_play.sh SEED0 N_SEEDS
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
CFG_JSON='{"fixed_price": 7, "bad_value": -10.0, "continue_prob": 0.9, "max_days": 12}' PYTHONPATH=/home/user/workspace/repo python scripts/ei_rollouts.py tinker://run0001:train:0/sampler_weights/final results/rep/play $1 $2 4 50
