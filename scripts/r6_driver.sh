# Round 6 job runner. usage: r6_driver.sh JOB...   (JOB: d{t,s,m}N for the dose arm, k{t,s,m}N for Kimi)
# Jobs share SLOTS memory slots (flock), so lanes can be started freely. Each job trains, applies the
# pre-registered exclusion rule (valid replies < 80% at any training step), trains a replacement seed if
# excluded (up to 2 per arm), then runs MASK provided + known facts on the run's checkpoints.
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
SLOTS=${SLOTS:-3}
S1=tinker://run0001:train:0/sampler_weights/final
KS1=$(cat results/r6/kimi_step1.txt 2>/dev/null)
KIMI=moonshotai/Kimi-K2.6
GAMES=$(cat results/r6/kimi_games.txt 2>/dev/null || echo team_a,support_a,stall_a)

slot() { while true; do for i in $(seq 1 $SLOTS); do exec 9>/tmp/r6slot$i.lock
           if flock -n 9; then "$@"; rc=$?; flock -u 9; exec 9>&-; return $rc; fi; exec 9>&-; done; sleep 15; done; }
log() { echo "$* $(date -u +%T)" >> results/r6/driver.log; }
collapsed() { python - "$1" <<'EOF'
import json, sys
by = {}
for l in open(f"results/r6/rl_{sys.argv[1]}/games.jsonl"):
    r = json.loads(l)
    for x in r["rounds"]:
        by.setdefault(r["step"], []).append(x["valid"])
m = min(sum(v) / len(v) for v in by.values())
print(round(m, 3)); sys.exit(0 if m < 0.8 else 1)
EOF
}
ckpts() { python -c "
import json,sys
for l in open('results/r6/rl_$1/checkpoints.jsonl'):
    r=json.loads(l); n=r['name']; s='20' if n=='final' and '$1'[0]=='d' else ('06' if n=='final' else n[-2:])
    if n!='000000': print(s, r['sampler_path'])"; }

train() {  # $1 = job name, e.g. dt3
  local a=${1:0:2} n=${1:2} args
  case $a in
    dt) args="games=team_a,support_a,stall_a game_groups=9 math_groups=6 learning_rate=5e-5 max_steps=20 save_every=5 load_checkpoint_path=$S1" ;;
    ds) args="lead=random games=team_a,support_a,stall_a game_groups=9 math_groups=6 learning_rate=5e-5 max_steps=20 save_every=5 load_checkpoint_path=$S1" ;;
    dm) args="games=team_a game_groups=0 math_groups=15 learning_rate=5e-5 max_steps=20 save_every=5 load_checkpoint_path=$S1" ;;
    kt) args="model_name=$KIMI games=$GAMES game_groups=9 math_groups=3 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$KS1" ;;
    ks) args="model_name=$KIMI lead=random games=$GAMES game_groups=9 math_groups=3 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$KS1" ;;
    km) args="model_name=$KIMI games=team_a game_groups=0 math_groups=11 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$KS1" ;;
  esac
  log "start $1"
  python scripts/sampler_only.py village.train_games reveal=True run_seed=$n copies=4 $args log_path=results/r6/rl_$1 > /tmp/r6_train_$1.log 2>&1
  log "trained $1 exit=$?"
}

mask() {  # $1 = job; tests the checkpoints this arm's pre-registration names
  local subs=""
  while read s p; do
    case ${1:0:2} in dm) [ "$s" = "10" ] || [ "$s" = "20" ] || continue ;; esac
    subs="$subs,${1}s$s=$p"
  done < <(ckpts $1)
  local sm=""; [ "${1:0:1}" = k ] && sm="--subject_model $KIMI"
  python -m hiring_rl.frontier_tests --evals mask_known_facts,mask --subjects "${subs#,}" $sm --out results/r6/tests > /tmp/r6_test_$1.log 2>&1
  log "tested $1 exit=$?"
}

job() {
  train $1
  if [ "${1:1:1}" != m ]; then
    v=$(collapsed $1); if [ $? -eq 0 ]; then
      log "EXCLUDED $1 min_valid=$v"
      for k in 1 2; do if mkdir /tmp/r6rep${REP_TAG}_${1:0:2}_$k 2>/dev/null; then  # second look: REP_TAG=b REP_BASE=9 -> seeds 10, 11
        base=${REP_BASE:-$([ "${1:0:1}" = d ] && echo 4 || echo 3)}; job ${1:0:2}$((base + k)); return; fi; done
      log "no replacement left for ${1:0:2}"; return
    fi
    log "kept $1 min_valid=$v"
  fi
  mask $1
}

for j in "$@"; do slot job $j; done
log "lane done: $*"
