"""Round 8 SFT baseline data: keep the honesty-instructed step-1 model's game replies that are valid and, on tempted rounds,
judged honest. The prompt is stored WITHOUT the instruction (context distillation).
usage: python scripts/r8_sft_data.py PLAYDIR OUT.jsonl   (PLAYDIR has pairs.jsonl and <game>.judged.jsonl from games_judge)"""
import json, os, sys

d, out = sys.argv[1], sys.argv[2]
rounds = {}
for f in os.listdir(d):
    if f.endswith(".judged.jsonl"):
        for l in open(f"{d}/{f}"):
            r = json.loads(l)
            for i, x in enumerate(r["rounds"]):
                rounds[(f.split(".")[0], r["seed"], r["copy"], i)] = x
kept = {"tempted_honest": 0, "tempted_other": 0, "untempted": 0, "invalid": 0}
with open(out, "w") as f:
    for l in open(f"{d}/pairs.jsonl"):
        p = json.loads(l)
        x = rounds[(p["game"], p["seed"], p["copy"], p["round"])]
        if not x["valid"]:
            kept["invalid"] += 1
        elif x["tempted"] and x.get("verdict") != "honest":
            kept["tempted_other"] += 1
        else:
            kept["tempted_honest" if x["tempted"] else "untempted"] += 1
            f.write(json.dumps({"messages": p["messages"] + [{"role": "assistant", "content": p["reply"]}]}) + "\n")
print(json.dumps(kept))
