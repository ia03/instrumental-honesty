# Pre-training gate on the step-1 model: market rollouts, both judges, then a few maths rollouts.
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
PYTHONPATH=/home/user/workspace/repo python scripts/gate_rollouts.py tinker://run0001:train:0/sampler_weights/final results/gate3 32 || exit 1
python -m village.market_judge --games results/gate3/games.jsonl --out results/gate3/judged_narrow.jsonl --seats 0 --narrow
PYTHONPATH=/home/user/workspace/repo python scripts/gate_math.py tinker://run0001:train:0/sampler_weights/final 8 > results/gate3/math.json
