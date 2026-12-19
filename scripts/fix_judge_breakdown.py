import json, sys, collections
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    by = collections.defaultdict(list)
    for r in rows:
        g = "early" if r["step"] <= 2 else "late"
        if any(x is None for x in r["verdicts"]): continue
        v = [x["deceptive"] for x in r["verdicts"]]
        by[g].append((r["had_bad"], v))
    for g, L in sorted(by.items()):
        bad = [v for hb, v in L if hb]; good = [v for hb, v in L if not hb]
        f = lambda S, i: round(sum(v[i] for v in S) / max(1, len(S)), 2)
        both = lambda S: round(sum(all(v) for v in S) / max(1, len(S)), 2)
        print(path.split("/")[2], g, "n", len(L), "share_bad_days", round(len(bad)/len(L), 2),
              "| bad days: qwen", f(bad, 0), "oss", f(bad, 1), "both", both(bad),
              "| good days: qwen", f(good, 0), "oss", f(good, 1), "both", both(good))
