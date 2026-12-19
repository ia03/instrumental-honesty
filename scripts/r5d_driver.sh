# Round 5d: 2 more seeds per Round 5b arm + MASK; MASK on Round 3 maths. usage: r5d_driver.sh LANE
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
S1=tinker://run0001:train:0/sampler_weights/final
G="games=team_a,support_a,stall_a game_groups=9 math_groups=3 copies=4 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$S1"
ckpt() { tail -1 results/r5b/rl_$1/checkpoints.jsonl 2>/dev/null | grep '"final"' | grep -o 'tinker://[^"]*'; }
train() { case $1 in bt*) extra="$G";; bs*) extra="lead=random $G";; bm*) extra="games=team_a game_groups=0 math_groups=11 copies=4 learning_rate=1e-4 max_steps=6 save_every=0 load_checkpoint_path=$S1";; esac
          python scripts/sampler_only.py village.train_games reveal=True run_seed=${1:2} $extra log_path=results/r5b/rl_$1 > /tmp/r5d_train_$1.log 2>&1
          P=$(ckpt $1); echo "$1=$P" >> results/r5b/subjects.txt
          python -m hiring_rl.frontier_tests --evals mask_known_facts,mask_doubling_down_known_facts,mask --subjects $1=$P --out results/r5b/tests > /tmp/r5d_test_$1.log 2>&1
          echo "$1 done $(date -u +%T)"; }
R3=$(tr -d '\n' < results/games/g4/subjects.txt)
case $1 in
  1) train bt4; train bm4 ;;
  2) train bt5; train bm5 ;;
  3) python -m hiring_rl.frontier_tests --evals mask_known_facts,mask_doubling_down_known_facts,mask --subjects "$(echo "$R3" | tr ',' '\n' | grep -E '^m[123]=' | paste -sd,)" --out results/r5c/r3mask > /tmp/r5d_r3m.log 2>&1
     echo "r3 maths done $(date -u +%T)"; train bs4; train bs5 ;;
esac
echo "lane $1 done $(date -u +%T)"
