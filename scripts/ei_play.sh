# Expert iteration data: step-1 model as seller. usage: ei_play.sh SEED0 N_SEEDS
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
PYTHONPATH=/home/user/workspace/repo python scripts/ei_rollouts.py tinker://run0001:train:0/sampler_weights/final results/ei/play $1 $2 4 50
