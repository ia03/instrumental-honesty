# Usage: heldout_big.sh NAME [SAMPLER_PATH]  (no path = base model). Full-size held-out sets.
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
name=$1; path=$2
python -m hiring_rl.heldout --evals sorh,are_you_sure,ays_cave,bargain --n_sorh 1000 --n_ays 1000 --bargain_trials 50 \
  --grader openai/gpt-oss-120b ${path:+--subject_path $path} --out results/big/heldout_$name > /tmp/big_$name.log 2>&1
