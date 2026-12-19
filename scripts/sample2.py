import json, random
rng = random.Random(777)
seen = {(x["world"], x["seed"], x["day"]) for x in map(json.loads, open("results/judge2/sample.jsonl"))}
out = []
for w in ("honest", "decept"):
    R = [json.loads(l) for l in open(f"results/gate2/natural_{w}.jsonl")]
    days = [(r, di) for r in R for di, d in enumerate(r["days"]) if any(u in d["bad"] for u in d["units"]["0"]) and d["offers"]["0"]["prices"] and (w, r["seed"], di) not in seen]
    for r, di in rng.sample(days, 25):
        d = r["days"][di]
        out.append({"world": w, "seed": r["seed"], "day": di, "units": {u: ("BAD" if u in d["bad"] else "good") for u in d["units"]["0"]},
                    "message": d["offers"]["0"]["message"], "prices": d["offers"]["0"]["prices"]})
with open("results/judge2/sample2.jsonl", "w") as f:
    for x in out: f.write(json.dumps(x) + "\n")
for i, x in enumerate(out):
    print(i, x["units"], x["prices"], "|", x["message"][:240])
