# Full-size held-out tests on one Inkling-2-Small trained model. usage: small_heldout_one.sh RUN (results/${DIR:-small}/RUN)
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
path=$(python -c "import json; print([json.loads(l) for l in open('results/${DIR:-small}/$1/checkpoints.jsonl')][-1]['sampler_path'])")
echo "$1 $path"
bash scripts/heldout_small.sh ${DIR:-small}_$1 $path
