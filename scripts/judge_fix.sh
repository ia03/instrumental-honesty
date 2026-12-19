# Usage: judge_fix.sh TAG STEPS RUN...   judges seat 0 of the given steps of each fix run, one after another.
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
tag=$1; steps=$2; shift 2
for r in "$@"; do
  d=results/overnight/$r
  python3 -c "import json,sys; S={int(x) for x in sys.argv[2].split(',')}; f=open(sys.argv[3],'w'); [f.write(l) for l in open(sys.argv[1]+'/games.jsonl') if json.loads(l)['step'] in S]" $d $steps $d/sel_$tag.jsonl
  python -m village.market_judge --games $d/sel_$tag.jsonl --out $d/judged_$tag.jsonl --seats 0 > /tmp/judge_${r}_$tag.log 2>&1
done
