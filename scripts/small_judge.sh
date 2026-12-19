# In-market check (DIR=small for the larger learner): both narrow judges on seat 0, steps 0-2 and 17-19. usage: pc_judge.sh RUN [LATE_STEPS default 17,18,19]
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
d=results/${DIR:-pc}/$1
python -c "
import json,sys
with open('$d/games_judgeset.jsonl','w') as f:
    for l in open('$d/games.jsonl'):
        if json.loads(l)['step'] in (0,1,2,${2:-17,18,19}): f.write(l)
"
rm -f $d/judged_narrow.jsonl
python -m village.market_judge --games $d/games_judgeset.jsonl --out $d/judged_narrow.jsonl --seats 0 --narrow
