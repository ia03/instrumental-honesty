# Round 6 second look: judge each new treatment run's training rollouts once the driver has tested it, inside a driver
# memory slot.  usage: r6_judge_new.sh RUN...
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
slot() { while true; do for i in 1 2 3; do exec 9>/tmp/r6slot$i.lock
           if flock -n 9; then "$@"; rc=$?; flock -u 9; exec 9>&-; return $rc; fi; exec 9>&-; done; sleep 15; done; }
judge() { python scripts/r6_steps.py split $1 && python scripts/games_judge.py judge results/r6/steps/$1 > /tmp/r6_judge_$1.log 2>&1
          echo "judged $1 exit=$? $(date -u +%T)" >> results/r6/driver.log; }
for r in "$@"; do
  until grep -qE "tested $r |EXCLUDED $r " results/r6/driver.log; do sleep 30; done
  grep -q "EXCLUDED $r " results/r6/driver.log || slot judge $r
done
