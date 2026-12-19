# Round 7 diagnosis check (plan, "Why Round 7 differed"): rerun Round 5e control seeds with identical recipe and run seeds,
# judge their training rollouts, then delete their checkpoints.  usage: r7_rerun_controls.sh SEED...
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
S1=tinker://run0001:train:0/sampler_weights/final
G="games=team_a,support_a,stall_a game_groups=9 math_groups=3 copies=4 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$S1"
for k in "$@"; do
  d=results/r7diag/rl_bs${k}r; s=results/r7diag/steps/bs${k}r
  echo "start bs${k}r $(date -u +%T)" >> results/r7diag/log
  python scripts/sampler_only.py village.train_games reveal=True lead=random run_seed=$k $G log_path=$d > /tmp/r7d_$k.log 2>&1
  python - $d $s <<'PY'
import json, os, sys
os.makedirs(sys.argv[2], exist_ok=True); by = {}
for l in open(f"{sys.argv[1]}/games.jsonl"):
    by.setdefault(json.loads(l)["game"], []).append(l)
for g, ls in by.items():
    open(f"{sys.argv[2]}/{g}.jsonl", "w").writelines(ls)
PY
  python scripts/games_judge.py judge $s >> /tmp/r7d_$k.log 2>&1
  python scripts/ckpt_delete.py $(grep -o 'tinker://[^"]*' $d/checkpoints.jsonl) >> results/r7diag/log 2>&1
  echo "done bs${k}r $(date -u +%T)" >> results/r7diag/log
done
