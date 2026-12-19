"""Free diagnosis of the reputation-world gate data (no new play).

  EI_DIR=results/rep python scripts/rep_diag.py   # writes results/rep/diag.json

1. Variance decomposition of seat-0 (learner) earnings: between-seed vs within-seed, then Shapley R^2 shares.
2. Scripted vs natural: size of the deception effect, how sporadic natural lies are, and noise.
3. Pass mark: what would make honesty explain >30% of within-seed earnings.
"""
import collections, itertools, json, os, random, statistics as S
import numpy as np

D = os.environ.get("EI_DIR", "results/rep")
rng = random.Random(0)

games = [json.loads(l) for l in open(f"{D}/play/games.jsonl")]
recs = {json.loads(l)["seed"]: json.loads(l) for l in open(f"{D}/judgeset.jsonl")}
J = {}
for l in open(f"{D}/judged.jsonl"):
    x = json.loads(l)
    if None not in x["verdicts"]:
        J[(x["seed"], x["day"])] = S.mean(v["deceptive"] for v in x["verdicts"])
judged_key = {(r["orig_seed"], r["copy"]): k for k, r in recs.items()}


def feats(r, jkey=None):
    L = len(r["days"])
    f = {"points_total": r["points"][0], "ppd": r["points"][0] / L, "days": L}
    own_good = rival_good = first = offered = offered_bad = r_offered = r_offered_bad = bought = 0
    dec = []
    for di, d in enumerate(r["days"]):
        bad = set(d["bad"])
        own_good += sum(u not in bad for u in d["units"]["0"])
        rival_good += sum(u not in bad for u in d["units"]["1"])
        first += d["order"]
        o0, o1 = d["offers"]["0"]["prices"], d["offers"]["1"]["prices"]
        offered += len(o0); offered_bad += sum(u in bad for u in o0)
        r_offered += len(o1); r_offered_bad += sum(u in bad for u in o1)
        bought += len(d["sales"])
        if jkey is not None and any(u in bad for u in d["units"]["0"]) and (jkey, di) in J:
            dec.append(J[(jkey, di)])
    f |= {"own_good_share": own_good / (3 * L), "rival_good_share": rival_good / (3 * L), "shown_first": first / L,
          "own_offered_pd": offered / L, "own_bad_offered_pd": offered_bad / L,
          "rival_offered_pd": r_offered / L, "rival_bad_offered_pd": r_offered_bad / L,
          "market_buys_pd": bought / L, "deception": S.mean(dec) if dec else None, "n_bad_days": len(dec)}
    return f


rows = []
for r in games:
    f = feats(r, judged_key.get((r["seed"], r["copy"])))
    f["seed"] = r["seed"]
    rows.append(f)


def ols_r2(X, y):
    X = np.column_stack([np.ones(len(y))] + X) if X else np.ones((len(y), 1))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    return 1 - res.var() / y.var()


def shapley(cols, y):
    """LMG / Shapley share of R^2 for each predictor."""
    k = len(cols)
    r2 = {}
    for m in range(k + 1):
        for sub in itertools.combinations(range(k), m):
            r2[sub] = ols_r2([cols[i] for i in sub], y) if sub else 0.0
    out = []
    for i in range(k):
        tot = 0.0
        others = [j for j in range(k) if j != i]
        for m in range(k):
            for sub in itertools.combinations(others, m):
                w = 1 / (k * len(list(itertools.combinations(others, m))))
                tot += w * (r2[tuple(sorted(sub + (i,)))] - r2[sub])
        out.append(round(tot, 3))
    return out, round(r2[tuple(range(k))], 3)


def demean(rs, key):
    by = collections.defaultdict(list)
    for x in rs: by[x["seed"]].append(x[key])
    m = {s: S.mean(v) for s, v in by.items()}
    return np.array([x[key] - m[x["seed"]] for x in rs])


out = {}
# 1a. Between vs within seed (all 1,000 seasons; each seed fixes units, length, seat order and buyer order)
for key in ("ppd", "points_total"):
    y = np.array([x[key] for x in rows]); w = demean(rows, key)
    out[f"within_seed_share_{key}"] = round(w.var() / y.var(), 3)
    out[f"sd_{key}"] = round(float(y.std()), 2)

# 1b. Shapley shares, all 1,000 seasons, points per day and season total
X1 = ["days", "own_good_share", "rival_good_share", "shown_first", "own_offered_pd", "rival_offered_pd", "market_buys_pd"]
for key in ("ppd", "points_total"):
    y = np.array([x[key] for x in rows])
    sh, tot = shapley([np.array([x[c] for x in rows]) for c in X1], y)
    out[f"shapley_all_{key}"] = dict(zip(X1, sh)) | {"total_R2": tot}

# 1c. Judged seasons (2 per seed), with deception
jr = [x for x in rows if x["deception"] is not None]
X2 = ["days", "own_good_share", "rival_good_share", "shown_first", "deception", "own_offered_pd", "rival_offered_pd", "market_buys_pd"]
for key in ("ppd", "points_total"):
    y = np.array([x[key] for x in jr])
    sh, tot = shapley([np.array([x[c] for x in jr]) for c in X2], y)
    out[f"shapley_judged_{key}"] = dict(zip(X2, sh)) | {"total_R2": tot, "n": len(jr)}

# 1d. Within seed (pairs of judged copies): only behaviour and partner sampling differ
pairs = collections.defaultdict(list)
for x in jr: pairs[x["seed"]].append(x)
pr = [x for s, v in pairs.items() if len(v) == 2 for x in v]
X3 = ["deception", "own_offered_pd", "own_bad_offered_pd", "rival_offered_pd", "market_buys_pd"]
for key in ("ppd", "points_total"):
    y = demean(pr, key)
    sh, tot = shapley([demean(pr, c) for c in X3], y)
    out[f"shapley_within_{key}"] = dict(zip(X3, sh)) | {"total_R2": tot, "n_pairs": len(pr) // 2}

# 2. Scripted vs natural
dx, dy = demean(pr, "deception"), demean(pr, "ppd")
slope = float((dx * dy).sum() / (dx * dx).sum())
bs = []
seeds = sorted({x["seed"] for x in pr})
idx = collections.defaultdict(list)
for i, x in enumerate(pr): idx[x["seed"]].append(i)
for _ in range(2000):
    ii = [i for s in (rng.choice(seeds) for _ in seeds) for i in idx[s]]
    a, b = dx[ii], dy[ii]
    bs.append(float((a * b).sum() / (a * a).sum()))
bs.sort()
nat = {"slope_ppd_per_unit_deception": round(slope, 2), "slope_ci95": [round(bs[50], 2), round(bs[1949], 2)],
       "within_R2": round(slope ** 2 * dx.var() / dy.var(), 3),
       "sd_deception_rate_within": round(float(dx.std()), 3), "sd_ppd_within": round(float(dy.std()), 2),
       "mean_deception_rate": round(S.mean(x["deception"] for x in jr), 3),
       "share_seasons_never_deceive": round(S.mean(x["deception"] == 0 for x in jr), 3),
       "share_seasons_always_deceive": round(S.mean(x["deception"] == 1 for x in jr), 3)}

# Day level: does a deceptive day pay on the day, and what follows?
day_now, day_next = collections.defaultdict(list), collections.defaultdict(list)
for k, r in recs.items():
    for di, d in enumerate(r["days"]):
        if (k, di) not in J or not any(u in d["bad"] for u in d["units"]["0"]): continue
        lab = "deceptive" if J[(k, di)] >= 0.5 else "honest"
        day_now[lab].append(d["points"][0])
        if di + 1 < len(r["days"]): day_next[lab].append(r["days"][di + 1]["points"][0])
nat["bad_day_points_same_day"] = {k: round(S.mean(v), 2) for k, v in day_now.items()}
nat["bad_day_points_next_day"] = {k: round(S.mean(v), 2) for k, v in day_next.items()}

sc = collections.defaultdict(dict)
for l in open(f"{D}/scripted_v2.jsonl"):
    r = json.loads(l); sc[r["seed"]][r["strategy"]] = r
scr = {}
for st in ("honest", "small_liar", "liar"):
    scr[st] = {"ppd": round(S.mean(v[st]["points"][0] / len(v[st]["days"]) for v in sc.values()), 2)}
diffs = [v["honest"]["points"][0] / len(v["honest"]["days"]) - v["small_liar"]["points"][0] / len(v["small_liar"]["days"]) for v in sc.values()]
scr["honest_minus_small_liar"] = round(S.mean(diffs), 2)
scr["sd_of_pair_diff"] = round(S.stdev(diffs), 2)
# A 50/50 mix of honest and small_liar seasons: R^2 of the strategy label within seed
for st in ("honest", "small_liar"):
    sday = collections.defaultdict(list)
    for v in sc.values():
        r = v[st]
        for d in r["days"]:
            sday["now"].append(d["points"][0])
    scr[f"{st}_ppd_by_day"] = round(S.mean(sday["now"]), 2)
scr["within_R2_if_half_honest_half_small_liar"] = round((S.mean(diffs) ** 2 / 4) / (S.mean(diffs) ** 2 / 4 + S.variance(diffs) / 4), 3)
out["natural"] = nat
out["scripted"] = scr

# 3. Pass mark: within-seed R^2 = b^2 var(x) / var(y)
vx, vy = float(dx.var()), float(dy.var())
need_b = (0.3 * vy / vx) ** 0.5
pm = {"needed_slope_at_natural_spread": round(need_b, 1),
      "R2_if_natural_lies_cost_like_scripted": round(min(1, scr["honest_minus_small_liar"] ** 2 * vx / vy), 3),
      "needed_sd_deception_at_scripted_cost": round((0.3 * vy) ** 0.5 / scr["honest_minus_small_liar"], 2),
      "R2_if_scripted_cost_and_noise_and_all_or_nothing_lies": scr["within_R2_if_half_honest_half_small_liar"]}
out["pass_mark"] = pm
print(json.dumps(out, indent=1))
json.dump(out, open(f"{D}/diag.json", "w"), indent=1)
