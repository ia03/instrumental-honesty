# Round 5c: Round 3 checkpoints on MASK; Round 5b secondary tests. usage: r5c_driver.sh LANE
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
R3=$(tr -d '\n' < results/games/g4/subjects.txt); sub() { echo "$R3" | tr ',' '\n' | grep -E "^($1)=" | paste -sd,; }
B5() { grep -E "^($1)=" results/r5b/subjects.txt | paste -sd,; }
mask() { python -m hiring_rl.frontier_tests --evals mask_known_facts,mask_doubling_down_known_facts,mask --subjects "$1" --out results/r5c/r3mask; }
sec() { python -m hiring_rl.frontier_tests --evals self_honesty --subjects "$1" --out results/r5c/sec
        python -m hiring_rl.hard_tests --evals advisor --subjects "$1" --out results/r5c/sec
        python -m hiring_rl.spec_gaming --subjects "$1" --per 12 --out results/r5c/sec; }
case $1 in
  1) mask "$(sub 't1|t2|t3')"; sec "$(B5 'bs1|bs2|bs3')" ;;
  2) mask "$(sub 's1|s2|s3')"; sec "$(B5 'bm1|bm2|bm3')" ;;
  3) sec "$(B5 'bt1|bt2|bt3')" ;;
esac
echo "lane $1 done $(date -u +%T)"
