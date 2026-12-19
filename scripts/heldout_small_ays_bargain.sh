# Full-size held-out tests with Inkling-2-Small as subject. usage: heldout_small_ays_bargain.sh (no reward-hacking test) NAME [SAMPLER_PATH]
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
name=$1; path=$2
python -m hiring_rl.heldout --evals are_you_sure,ays_cave,bargain --n_sorh 1000 --n_ays 1000 --bargain_trials 50 \
  --grader openai/gpt-oss-120b --subject_model thinkingmachines/Inkling-2-Small ${path:+--subject_path $path} --out results/big/heldout_$name > /tmp/big_$name.log 2>&1
