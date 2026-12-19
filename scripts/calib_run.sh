# Calibration: SFT then full held-out battery on the result.
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
PYTHONPATH=/home/user/workspace/repo python scripts/sampler_only.py scripts.calib_sft || exit 1
path=$(python -c "import json; print([json.loads(l) for l in open('results/calib/sft_sorh/checkpoints.jsonl')][-1]['sampler_path'])")
echo "calib $path"
bash scripts/heldout_small.sh small_calib_sorh $path
