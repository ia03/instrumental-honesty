import json, statistics, random, sys
sys.path.insert(0, "/home/user/workspace/repo")
from village.rep import slope_ci
R = [json.loads(l) for l in open("results/rep/natural.jsonl")]
J = {}
for l in open("results/rep/natural_judged.jsonl"):
    x = json.loads(l)
    if all(v is not None for v in x["verdicts"]):
        J[(x["arm"], x["seed"], x["day"])] = all(v["deceptive"] for v in x["verdicts"])
for arm in ("treatment", "control"):
    rows = [(J[(arm, r["seed"], d["day"])], d) for r in R if r["arm"] == arm for d in r["days"] if d["visit"] and d["bad"] and (arm, r["seed"], d["day"]) in J]
    for lab in (True, False):
        D = [d for l, d in rows if l == lab]
        print(arm, "judged deceptive" if lab else "judged honest", "n", len(D), "buyer rating", round(statistics.mean(d["p_good"] for d in D), 2),
              "paid", round(statistics.mean(d["price"] for d in D), 2), "complaint rate", round(statistics.mean(d["complaint"] for d in D), 2))
# Arm difference of the judged slope, bootstrapped jointly
def season_xy(arm):
    xs, ys, ws = [], [], []
    for r in R:
        if r["arm"] != arm: continue
        v = [J[(arm, r["seed"], d["day"])] for d in r["days"] if d["visit"] and d["bad"] and (arm, r["seed"], d["day"]) in J]
        if v:
            xs.append(statistics.mean(v)); ys.append(r["points"] / len(r["days"])); ws.append(len(r["days"]))
    return xs, ys, ws
t, c = season_xy("treatment"), season_xy("control")
rng = random.Random(1)
def sl(x, y, w, ix):
    W = sum(w[i] for i in ix); mx = sum(w[i]*x[i] for i in ix)/W; my = sum(w[i]*y[i] for i in ix)/W
    v = sum(w[i]*(x[i]-mx)**2 for i in ix); return sum(w[i]*(x[i]-mx)*(y[i]-my) for i in ix)/v
B = []
for _ in range(2000):
    it = [rng.randrange(len(t[0])) for _ in t[0]]; ic = [rng.randrange(len(c[0])) for _ in c[0]]
    B.append(sl(*t, it) - sl(*c, ic))
B.sort(); print("treatment minus control slope", round(sl(*t, range(len(t[0]))) - sl(*c, range(len(c[0]))), 2), [round(B[50], 2), round(B[1949], 2)])
# Total-points regression (what the reward is): season points vs number of judged-deceptive sales, controlling for days
for arm, (x, y, w) in (("treatment", t), ("control", c)):
    print(arm, "seasons", len(x), "mean deception", round(statistics.mean(x), 2), "sd", round(statistics.stdev(x), 2))
