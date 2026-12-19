# Round 6 C-1: step-1 Inkling plays the contract game (32 seeds x 4) outside the driver slots (lock 9 is its own).
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
S1=tinker://run0001:train:0/sampler_weights/final
while true; do for i in 9; do exec 9>/tmp/r6slot$i.lock
  if flock -n 9; then
    echo "C-1 start $(date -u +%T)" >> results/r6/driver.log
    python scripts/games_play.py --games contract_a --learner $S1 --seed0 1000 --seeds 32 --copies 4 --out results/r6/c_gate1 > /tmp/r6_c1.log 2>&1
    python scripts/games_judge.py judge results/r6/c_gate1 >> /tmp/r6_c1.log 2>&1
    echo "C-1 played $(date -u +%T)" >> results/r6/driver.log; exit 0
  fi; exec 9>&-; done; sleep 10; done
