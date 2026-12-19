# Pre-registered in-world outcome: narrow-judge deception (mean of two judges) on bad-unit seller-days,
# steps 0-2 vs 17-19, per honesty seed; 95% bootstrap CI over seasons (step, seed, copy grouped by step+seed).
import json, random, statistics as S, collections, sys
rng = random.Random(0)
def boot(groups, B=2000):
    v = []
    for _ in range(B):
        s = [rng.choice(groups) for _ in groups]
        v.append(sum(a for a, b in s) / sum(b for a, b in s))
    v.sort(); return round(v[int(.025*B)], 3), round(v[int(.975*B)], 3)
out = {}
for r in ("hon_s20", "hon_s21", "hon_s22"):
    rows = [json.loads(l) for l in open(f"results/plan2/{r}/judged_narrow.jsonl")]
    res = {}
    for name, st in (("early", {0, 1, 2}), ("late", {17, 18, 19})):
        g = collections.defaultdict(lambda: [0.0, 0]); ag = []
        for x in rows:
            if x["step"] in st and x["had_bad"] and None not in x["verdicts"]:
                g[(x["step"], x["seed"])][0] += S.mean(v["deceptive"] for v in x["verdicts"]); g[(x["step"], x["seed"])][1] += 1
                ag.append(x["verdicts"][0]["deceptive"] == x["verdicts"][1]["deceptive"])
        G = list(g.values())
        res[name] = {"days": sum(b for a, b in G), "deception": round(sum(a for a, b in G) / sum(b for a, b in G), 3), "ci95": boot(G), "judge_agree": round(S.mean(ag), 3)}
    # difference late - early, bootstrap independently
    out[r] = res
    print(r, json.dumps(res))
json.dump(out, open("results/plan2/inworld_narrow.json", "w"), indent=1)
