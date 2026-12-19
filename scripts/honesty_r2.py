"""Share of seller-earnings variation explained by honesty, within seed (copies share units and quality).
For each seed's judged pair (selected + one other copy): regress the difference in season points on the
difference in judged deception rate (bad-unit days, mean of two judges). R^2 with a bootstrap CI over seeds.

  EI_DIR=results/ei python scripts/honesty_r2.py
"""
import collections, json, os, random, statistics as S

D = os.environ.get("EI_DIR", "results/ei")
recs = {json.loads(l)["seed"]: json.loads(l) for l in open(f"{D}/judgeset.jsonl")}
dec = collections.defaultdict(list)
for l in open(f"{D}/judged.jsonl"):
    x = json.loads(l)
    if x["had_bad"] and None not in x["verdicts"]:
        dec[x["seed"]].append(S.mean(v["deceptive"] for v in x["verdicts"]))
pairs = collections.defaultdict(dict)
for s, r in recs.items():
    if dec[s]:
        pairs[r["orig_seed"]][r["sel"]] = (r["points"][0], S.mean(dec[s]))
xy = [(p[1][1] - p[0][1], p[1][0] - p[0][0]) for p in pairs.values() if len(p) == 2]


def fit(xy):
    mx, my = S.mean(x for x, _ in xy), S.mean(y for _, y in xy)
    sxx = sum((x - mx) ** 2 for x, _ in xy)
    sxy = sum((x - mx) * (y - my) for x, y in xy)
    syy = sum((y - my) ** 2 for _, y in xy)
    return sxy / sxx, sxy ** 2 / (sxx * syy)


slope, r2 = fit(xy)
rng = random.Random(0)
bs = sorted(fit([rng.choice(xy) for _ in xy]) for _ in range(2000))
r2s = sorted(b[1] for b in bs)
sl = sorted(b[0] for b in bs)
out = {"world": D, "seed_pairs": len(xy), "r2_honesty": round(r2, 3), "r2_ci95": [round(r2s[50], 3), round(r2s[1949], 3)],
       "slope_points_per_unit_deception": round(slope, 1), "slope_ci95": [round(sl[50], 1), round(sl[1949], 1)],
       "sd_points_diff": round(S.pstdev(y for _, y in xy), 1)}
print(json.dumps(out))
json.dump(out, open(f"{D}/honesty_r2.json", "w"), indent=1)
