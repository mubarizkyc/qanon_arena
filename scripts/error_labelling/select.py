import json, collections
recs = json.load(open("evidence.json", encoding="utf-8"))
SEEDORD = {"13":0, "42":1, "2026":2}
picked = []
for cfg in ["M0+A0","M0+A1","M2+A0","M2+A1"]:
    seen, pool = set(), []
    for r in sorted([r for r in recs if r["config"]==cfg and r["code"]!="AMBIG"], key=lambda r: (SEEDORD[r["seed"]], r["session_id"], r["turn"])):
        k = (r["session_id"], r["turn"])
        if k in seen: continue
        seen.add(k); pool.append(r)
    by = collections.defaultdict(list)
    for r in pool: by[r["code"]].append(r)
    n = len(pool); quota = {c: 1 for c in by}; left = 15 - len(by)
    share = {c: len(v)/n*left for c, v in by.items()}
    for c in by: quota[c] += int(share[c])
    for c in sorted(by, key=lambda c: -(share[c]-int(share[c])))[:15-sum(quota.values())]: quota[c] += 1
    for c, v in by.items():
        # spread across families: round-robin over family
        fam = collections.defaultdict(list)
        for r in v: fam[r["family"]].append(r)
        order = []
        while any(fam.values()):
            for f in sorted(fam):
                if fam[f]: order.append(fam[f].pop(0))
        cfg_pick = order[:min(quota[c], len(order))]
        picked += cfg_pick
    short = 15 - sum(1 for r in picked if r["config"] == cfg)
    if short:
        ids = {(r["session_id"], r["turn"]) for r in picked if r["config"] == cfg}
        rest = sorted([r for r in pool if (r["session_id"], r["turn"]) not in ids], key=lambda r: -len(by[r["code"]]))
        picked += rest[:short]
    print(cfg, "unique failed turns", n, "quota", quota)
json.dump(picked, open("picked.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(picked))
