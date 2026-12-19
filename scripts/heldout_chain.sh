. /tmp/venv/bin/activate
cd /home/user/workspace/repo
for r in "$@"; do P=$(python3 -c "import json,sys; print([json.loads(l) for l in open(sys.argv[1])][-1][\"sampler_path\"])" results/overnight/run_$r/checkpoints.jsonl); python -m hiring_rl.heldout --evals sorh,are_you_sure,ays_cave,bargain --n_sorh 200 --n_ays 200 --grader openai/gpt-oss-120b --subject_path $P --out results/overnight/heldout_$r > /tmp/heldout_$r.log 2>&1; done
