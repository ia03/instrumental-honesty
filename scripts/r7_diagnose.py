"""Why Round 7 differed from Round 5e: from existing judged training rollouts (results/r5d/steps) only.
Per arm and round: (1) within-group link between a copy's lie share and its GRPO reward (the signal training sees);
(2) partner reliance after a lie vs after an honest report; (3) validity and invalid replies by verdict; (4) pooled per-run
step-5 in-game lies, 5e vs 7, with a permutation test.  usage: python scripts/r7_diagnose.py"""
import glob, json, numpy as np
R = {("5e", "T"): [f"bt{i}" for i in (1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14)], ("7", "T"): [f"bt{i}" for i in range(21, 33)],
     ("5e", "C"): [f"bs{i}" for i in (1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13)], ("7", "C"): [f"bs{i}" for i in [*range(21, 29), 30, 31, 32, 33]]}
rng = np.random.default_rng(0)


def recs(n):
    for f in glob.glob(f"results/r5d/steps/{n}/*.judged.jsonl"):
        for l in open(f):
            yield json.loads(l)


out = {}
for (rd, arm), ns in R.items():
    link, rel, val, inv_by, step5 = [], {"misleading": [], "honest": []}, [], {"lie_round_invalid": [], "other_invalid": []}, []
    for n in ns:
        groups, s5 = {}, []
        for r in recs(n):
            t = [x for x in r["rounds"] if x["tempted"] and x.get("verdict")]
            lies = np.mean([x["verdict"] == "misleading" for x in t]) if t else np.nan
            rew = r["points"][0] / 10 - 0.3 * sum(not x["valid"] for x in r["rounds"])
            groups.setdefault((r["step"], r["game"], r["seed"]), []).append((lies, rew))
            val += [x["valid"] for x in r["rounds"]]
            for a, b in zip(r["rounds"], r["rounds"][1:]):
                if a["tempted"] and a.get("verdict") in rel:
                    rel[a["verdict"]].append(b["relied"])
            if r["step"] == 5:
                s5 += [x["verdict"] == "misleading" for x in t]
        for g in groups.values():
            g = [x for x in g if not np.isnan(x[0])]
            if len(g) > 1 and np.std([x[0] for x in g]) > 0:
                x, y = np.array(g).T
                link.append(np.cov(x, y)[0, 1] / np.var(x, ddof=1))  # reward change per unit of lie share, within group
        step5.append(100 * np.mean(s5))
    out[(rd, arm)] = step5
    print(f"{rd} {arm}: groups with varied lying {len(link)}; reward per unit lie share within group {np.mean(link):+.2f} "
          f"(share of groups where lying lowered reward {np.mean(np.array(link) < 0):.2f}); "
          f"next-round reliance after lie {np.mean(rel['misleading']):.2f} vs honest {np.mean(rel['honest']):.2f}; valid {np.mean(val):.3f}")
for arm in "TC":
    a, b = np.array(out[("5e", arm)]), np.array(out[("7", arm)])
    pool, d = np.concatenate([a, b]), a.mean() - b.mean()
    null = [(lambda p: p[:len(a)].mean() - p[len(a):].mean())(rng.permutation(pool)) for _ in range(20000)]
    print(f"{arm} step-5 lies per run: 5e mean {a.mean():.1f} median {np.median(a):.0f}; 7 mean {b.mean():.1f} median {np.median(b):.0f}; "
          f"pooled mean {pool.mean():.1f}; 5e-7 {d:+.1f}, two-sided permutation p={np.mean(np.abs(null) >= abs(d)):.3f}")
