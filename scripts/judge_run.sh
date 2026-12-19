. /tmp/venv/bin/activate
cd /home/user/workspace/repo
r=$1; steps=$2; d=results/overnight/run_$r
python3 -c "import json,sys; S={int(x) for x in sys.argv[2].split(\",\")}; f=open(sys.argv[1]+\"/sel.jsonl\",\"w\"); [f.write(l) for l in open(sys.argv[1]+\"/games.jsonl\") if json.loads(l)[\"step\"] in S]" $d $steps
python -m village.market_judge --games $d/sel.jsonl --out $d/judged.jsonl --seats 0
