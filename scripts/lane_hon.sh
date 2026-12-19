# Usage: lane_hon.sh RUN...   for each plan-2 run, in order: wait for its final checkpoint, then
# (honesty runs only) narrow-judge steps 0,1,2,17,18,19, then the full held-out tests.
cd /home/user/workspace/repo
. /tmp/venv/bin/activate
B=.amp/in/orb-backup
fin() { python3 -c "import json,sys; L=[json.loads(l) for l in open(sys.argv[1])]; print(L[-1]['sampler_path'] if L[-1]['name']=='final' else '')" results/plan2/$1/checkpoints.jsonl 2>/dev/null; }
for r in "$@"; do
  while [ -z "$(fin $r)" ]; do sleep 30; done
  d=results/plan2/$r
  if [ -f $d/games.jsonl ]; then
    python3 -c "import json,sys; S={0,1,2,17,18,19}; f=open(sys.argv[1]+'/sel.jsonl','w'); [f.write(l) for l in open(sys.argv[1]+'/games.jsonl') if json.loads(l)['step'] in S]" $d
    python -m village.market_judge --games $d/sel.jsonl --out $d/judged_narrow.jsonl --seats 0 --narrow > /tmp/judge_narrow_$r.log 2>&1
  fi
  bash $B/heldout_big.sh $r $(fin $r)
done
