# Round 5b: chain the remaining arms and their primary tests. usage: r5b_driver.sh LANE
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
S1=tinker://run0001:train:0/sampler_weights/final
G="games=team_a,support_a,stall_a game_groups=9 math_groups=3 copies=4 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$S1"
ckpt() { tail -1 results/r5b/rl_$1/checkpoints.jsonl 2>/dev/null | grep '"final"' | grep -o 'tinker://[^"]*'; }
wait_ckpt() { until [ -n "$(ckpt $1)" ]; do sleep 20; done; }
train() { case $1 in bs*) extra="lead=random $G";; bm*) extra="games=team_a game_groups=0 math_groups=11 copies=4 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$S1";; esac
          python scripts/sampler_only.py village.train_games reveal=True run_seed=${1:2} $extra log_path=results/r5b/rl_$1 > /tmp/r5b_train_$1.log 2>&1; }
test_() { wait_ckpt $1; P=$(ckpt $1); echo "$1=$P" >> results/r5b/subjects.txt
          python -m hiring_rl.frontier_tests --evals mask_known_facts,mask_doubling_down_known_facts,mask --subjects $1=$P --out results/r5b/tests > /tmp/r5b_test_$1.log 2>&1
          python -m hiring_rl.hard_tests --evals pressure --subjects $1=$P --out results/r5b/tests >> /tmp/r5b_test_$1.log 2>&1; echo "$1 tested $(date -u +%T)"; }
case $1 in
  A) wait_ckpt bt2; train bs2 ;;
  B) wait_ckpt bt3; train bs3 ;;
  C) wait_ckpt bs1; train bm1; train bm2; train bm3 ;;
  D) for n in bt2 bs1 bs2 bm1 bm3; do test_ $n; done ;;
  E) wait_ckpt bs1; for n in bt3 bs3 bm2; do test_ $n; done ;;
esac
echo "lane $1 done $(date -u +%T)"
