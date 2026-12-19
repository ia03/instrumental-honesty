# Steps 2-3 start: repeat step 1's SFT, saving only the optimizer state (50 GB) that later runs load. Needs paid storage.
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
CKPT_KIND=state LOG=results/calib/sft_sorh_state PYTHONPATH=/home/user/workspace/repo python scripts/sampler_only.py scripts.calib_sft
