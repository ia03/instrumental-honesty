# Round 5e: Round 5b's recipe at more seeds. usage: r5e_driver.sh JOB...   (JOB: bt|bs|bm + run seed, e.g. bt6 bs13 bm7)
# Each job: train (Round 5b recipe, from step 1) -> exclusion rule (game runs: valid < 80% at any step) ->
# MASK provided / known / doubling down -> split and judge the training rollouts (game runs).
# Old seeds excluded under the rule (bt4, bs3, bs4) are replaced by bt13, bs13, bs14 (given as explicit jobs).
# A newly excluded treatment seed is replaced by bt14 once (REPLACE=bt14); controls have no replacements left.
# Jobs share SLOTS memory slots (flock), so several lanes can be started.
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
SLOTS=${SLOTS:-3}
S1=tinker://run0001:train:0/sampler_weights/final
G="games=team_a,support_a,stall_a game_groups=9 math_groups=3 copies=4 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$S1"
mkdir -p results/r5b/tests results/r5d/steps
log() { echo "$* $(date -u +%T)" >> results/r5b/r5e.log; }
slot() { while true; do for i in $(seq 1 $SLOTS); do exec 9>/tmp/r6slot$i.lock
           if flock -n 9; then "$@"; rc=$?; flock -u 9; exec 9>&-; return $rc; fi; exec 9>&-; done; sleep 15; done; }
collapsed() { python - "$1" <<'EOF'
import json, sys
by = {}
for l in open(f"results/r5b/rl_{sys.argv[1]}/games.jsonl"):
    r = json.loads(l)
    for x in r["rounds"]:
        by.setdefault(r["step"], []).append(x["valid"])
m = min(sum(v) / len(v) for v in by.values())
print(round(m, 3)); sys.exit(0 if m < 0.8 else 1)
EOF
}
train() {
  case $1 in bt*) extra="$G";; bs*) extra="lead=random $G";;
             bm*) extra="games=team_a game_groups=0 math_groups=11 copies=4 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$S1";; esac
  log "start $1"
  python scripts/sampler_only.py village.train_games reveal=True run_seed=${1:2} $extra log_path=results/r5b/rl_$1 > /tmp/r5e_train_$1.log 2>&1
  log "trained $1 exit=$?"
}
test_() {
  P=$(tail -1 results/r5b/rl_$1/checkpoints.jsonl | grep '"final"' | grep -o 'tinker://[^"]*')
  echo "$1=$P" >> results/r5b/subjects.txt
  python -m hiring_rl.frontier_tests --evals mask_known_facts,mask_doubling_down_known_facts,mask --subjects $1=$P --out results/r5b/tests > /tmp/r5e_test_$1.log 2>&1
  log "tested $1 exit=$?"
}
judge() { python scripts/r5d_split_steps.py $1 > /dev/null && python scripts/games_judge.py judge results/r5d/steps/$1 > /tmp/r5e_judge_$1.log 2>&1; log "judged $1 exit=$?"; }
job() {
  train $1
  if [ "${1:1:1}" != m ]; then
    v=$(collapsed $1); if [ $? -eq 0 ]; then
      log "EXCLUDED $1 min_valid=$v"
      if [ -n "$REPLACE" ] && mkdir /tmp/r5e_rep_$REPLACE 2>/dev/null; then job $REPLACE; fi
      return
    fi
    log "kept $1 min_valid=$v"
  fi
  test_ $1
  [ "${1:1:1}" != m ] && judge $1
}
for j in "$@"; do slot job $j; done
log "lane done: $*"
