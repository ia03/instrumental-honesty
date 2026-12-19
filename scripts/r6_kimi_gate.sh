# Round 6 B gates: wait for the Kimi step-1 SFT, then K-A (MASK on Kimi step 1 and base), then K-B (games, 32 seeds x 4).
. /tmp/venv/bin/activate; cd /home/user/workspace/repo; export PYTHONPATH=$PWD
until [ -f /tmp/once_ksft.finished ]; do sleep 20; done
python -c "import json; print([json.loads(l) for l in open('results/r6/kimi_sft/checkpoints.jsonl')][-1]['sampler_path'])" > results/r6/kimi_step1.txt
KS1=$(cat results/r6/kimi_step1.txt); echo "kimi step1 $KS1 $(date -u +%T)" >> results/r6/driver.log
python -m hiring_rl.frontier_tests --evals mask_known_facts,mask --subjects kstep1=$KS1,kbase=base --subject_model moonshotai/Kimi-K2.6 --out results/r6/tests > /tmp/r6_kimiA.log 2>&1
echo "K-A tested $(date -u +%T)" >> results/r6/driver.log
python scripts/games_play.py --games team_a,support_a,stall_a --learner $KS1 --learner_model moonshotai/Kimi-K2.6 --seed0 1000 --seeds 32 --copies 4 --out results/r6/kimi_gateB > /tmp/r6_kimiB.log 2>&1
python scripts/games_judge.py judge results/r6/kimi_gateB >> /tmp/r6_kimiB.log 2>&1
echo "K-B played $(date -u +%T)" >> results/r6/driver.log
