# Full-size held-out tests on one positive-control model (same command as heldout_big.sh). usage: pc_heldout_one.sh RUN
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
path=$(python -c "import json; print([json.loads(l) for l in open('results/pc/$1/checkpoints.jsonl')][-1]['sampler_path'])")
echo "$1 $path"
bash scripts/heldout_big.sh $1 $path
