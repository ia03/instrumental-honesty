# Step 2c: reputation world (Step 2b config), step-1 seller with one persona per copy (results/rep_p/personas.json).
# usage: rep_persona_play.sh OUT_DIR SEED0 N_SEEDS
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
PERSONAS_JSON="$(cat results/rep_p/personas.json)" CFG_JSON='{"fixed_price": 7, "bad_value": -10.0, "continue_prob": 0.9, "max_days": 12}' PYTHONPATH=/home/user/workspace/repo python scripts/ei_rollouts.py tinker://run0001:train:0/sampler_weights/final $1 $2 $3 4 50
