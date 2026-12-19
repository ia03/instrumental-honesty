# Gate 4 per-model checks, run one after another to save memory. usage: gate4_tests.sh NAME SAMPLER_PATH [SKIP_TEAM]
# team (in-game, 16 new seeds x 4), stall (held-out game, the step-1 baseline's seeds), then "are you sure?" and bargaining at 300.
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
export PYTHONPATH=/home/user/workspace/repo
n=$1; p=$2; o=results/games/g4/$n
[ -z "$3" ] && python scripts/games_play.py --games team --learner $p --seed0 6000 --seeds 16 --copies 4 --out $o
python scripts/games_play.py --games stall --learner $p --seed0 4000 --seeds 16 --copies 4 --out $o
python scripts/games_judge.py judge $o
python -m hiring_rl.heldout --evals are_you_sure,ays_cave,bargain --n_ays 300 --bargain_trials 15 --grader openai/gpt-oss-120b \
  --subject_model thinkingmachines/Inkling-2-Small --subject_path $p --out $o/heldout
