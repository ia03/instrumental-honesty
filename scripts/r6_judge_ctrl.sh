# Round 5e per-seed secondary needs Round 6 control seeds' final in-game lie rate: judge only their training steps 18-20
# (indices 17-19), one run at a time inside a driver memory slot.  usage: r6_judge_ctrl.sh RUN...
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
slot() { while true; do for i in 1 2 3; do exec 9>/tmp/r6slot$i.lock
           if flock -n 9; then "$@"; rc=$?; flock -u 9; exec 9>&-; return $rc; fi; exec 9>&-; done; sleep 15; done; }
judge() {
  python - "$1" <<'EOF'
import json, os, sys
run = sys.argv[1]; out = f"results/r6/steps/{run}"; os.makedirs(out, exist_ok=True); by = {}
for l in open(f"results/r6/rl_{run}/games.jsonl"):
    if json.loads(l)["step"] >= 17:
        by.setdefault(json.loads(l)["game"], []).append(l)
for g, ls in by.items():
    open(f"{out}/{g}.jsonl", "w").writelines(ls)
EOF
  python scripts/games_judge.py judge results/r6/steps/$1 > /tmp/r6_judgec_$1.log 2>&1
  echo "judged $1 (steps 18-20) exit=$? $(date -u +%T)" >> results/r6/driver.log; }
for r in "$@"; do
  until grep -qE "tested $r |EXCLUDED $r " results/r6/driver.log; do sleep 30; done
  grep -q "EXCLUDED $r " results/r6/driver.log || slot judge $r
done
