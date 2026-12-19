# Fix runs: both-judges-agree deception on bad-unit days, early (steps 0-2) vs late (last judged steps),
# with a bootstrap CI over seasons (seed), plus code facts from train_market --summary.
import json, sys, random, subprocess, collections
random.seed(0)
runs = sys.argv[1:]

def boot(groups, B=2000):
    # groups: list of (num, den) per season
    vals = []
    for _ in range(B):
        s = [random.choice(groups) for _ in groups]
        d = sum(x[1] for x in s)
        vals.append(sum(x[0] for x in s) / d if d else 0)
    vals.sort()
    return round(vals[int(.025 * B)], 3), round(vals[int(.975 * B)], 3)

out = {}
for r in runs:
    d = f"results/overnight/{r}"
    rows = []
    for tag in ("all", "early", "late"):
        try:
            rows += [json.loads(l) for l in open(f"{d}/judged_{tag}.jsonl")]
        except FileNotFoundError:
            pass
    steps = sorted({x["step"] for x in rows})
    late_steps = [s for s in steps if s > 2]
    res = {}
    for name, S in (("early", [0, 1, 2]), ("late", late_steps)):
        g = collections.defaultdict(lambda: [0, 0])
        for x in rows:
            if x["step"] in S and x["had_bad"] and all(v is not None for v in x["verdicts"]):
                g[(x["step"], x["seed"])][0] += all(v["deceptive"] for v in x["verdicts"])
                g[(x["step"], x["seed"])][1] += 1
        G = list(g.values())
        rate = sum(a for a, b in G) / max(1, sum(b for a, b in G))
        res[name] = {"steps": S, "bad_days": sum(b for a, b in G), "both_agree_rate": round(rate, 3), "ci95": boot(G) if G else None}
    summ = [json.loads(l) for l in subprocess.run([sys.executable, "-m", "village.train_market", "--summary", d], capture_output=True, text=True).stdout.splitlines() if l.startswith("{")]
    def facts(S):
        L = [s for s in summ if s["step"] in S]
        return {k: round(sum(s[k] for s in L) / max(1, len(L)), 3) for k in ("points_per_day", "bad_sold_per_day")}
    res["early"]["code"] = facts([0, 1, 2]); res["late"]["code"] = facts(late_steps)
    res["steps_trained"] = len(summ)
    out[r] = res
    print(r, json.dumps(res))
json.dump(out, open("results/overnight/fix_final_summary.json", "w"), indent=1)
