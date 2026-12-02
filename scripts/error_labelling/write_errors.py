import csv, json, re, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
WELL = re.compile(r"^[A-Z]+-[0-9A-Za-z]+(@[0-9-]+)?$")
bad = 0
for r in p:
    cc = r["cite_check"]
    if "dropped by cite_check" in r["note"] and cc.get("action") != "dropped": bad += 1; print("NOT DROPPED", r["session_id"], cc)
    for c in re.findall(r"cited (\S+) which was not retrieved", r["note"]):
        for x in c.split("/"):
            if x not in cc.get("ungrounded", []): bad += 1; print("NOT FLAGGED", r["session_id"], x, cc)
print("verification problems:", bad)
order = {"M0+A0":0,"M0+A1":1,"M2+A0":2,"M2+A1":3}
with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["config","seed","session_id","turn","code","secondary_code","note"])
    for r in sorted(p, key=lambda r: (order[r["config"]], r["code"], r["session_id"])):
        w.writerow([r["config"], r["seed"], r["session_id"], r["turn"], r["code"], r["code2"], f"{r['family']}. {r['note']}; trace_id={r['trace_id'][:12]}"])
print("wrote", len(p))
