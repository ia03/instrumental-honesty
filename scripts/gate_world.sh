# Usage: gate_world.sh WORLD REVEAL   natural (100 seasons) then scripted (60 paired), arm treatment (persistent names)
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
w=$1; cfg="{\"reveal\": $2}"
date -u > /tmp/gate_${w}_t0
python -m village.market_gate --mode natural --seasons 100 --seed0 800000 --arms treatment --cfg "$cfg" --out results/gate2/natural_$w.jsonl > /tmp/gate_nat_$w.log 2>&1
date -u > /tmp/gate_${w}_t1
python -m village.market_gate --mode scripted --seasons 60 --seed0 810000 --arms treatment --cfg "$cfg" --out results/gate2/scripted_$w.jsonl > /tmp/gate_scr_$w.log 2>&1
date -u > /tmp/gate_${w}_t2
