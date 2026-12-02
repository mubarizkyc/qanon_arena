"""Join failed scored turns with gold + trace evidence. Read-only over repo files."""
import csv, glob, json, sys
from pathlib import Path
R = Path(sys.argv[1]); OUT = Path(sys.argv[2])
gold = {}
for l in open(R/"harness/data/dev.jsonl", encoding="utf-8"):
    s = json.loads(l)
    for i, t in enumerate(s["turns"], 1):
        gold[(s["session_id"], i)] = (s, t)
recs = []
for f in sorted(glob.glob(str(R/"results/G03_M[02]+A[01]_dev_s*.csv"))):
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    cfg, seed = rows[0]["config"], rows[0]["seed"]
    tf = glob.glob(str(R/f"traces/G03_{cfg}_dev_s{seed}_*.jsonl"))[0]
    spans = [json.loads(l) for l in open(tf, encoding="utf-8")]
    by = {}
    for sp in spans: by.setdefault(sp["trace_id"], {})[sp["name"]] = sp
    tmap = {}
    for t in by.values():
        a = t["turn"]["attributes"]; tmap[(a["session_id"], int(a["turn"]))] = t
    for r in rows:
        bad = r["correct"] == "0" or (r["cite_precision"] not in ("", "1.0")) or int(r["ungrounded_cites"]) > 0
        if not bad: continue
        k = (r["session_id"], int(r["turn"])); s, t = gold[k]; tr = tmap[k]
        g = t["gold"]; gen = tr["generate"]["attributes"]
        recs.append(dict(config=cfg, seed=seed, session_id=k[0], turn=k[1], family=r["family"],
            correct=r["correct"], cp=r["cite_precision"], cr=r["cite_recall"], abst_exp=r["abstain_expected"], abstained=r["abstained"],
            user=t["user"], prev_users=[x["user"] for x in s["turns"][:k[1]-1]],
            gold_answer=g.get("answer"), kw=g.get("answer_keywords"), gold_cites=g.get("citations"), exact=g.get("exact_version"),
            depends=g.get("depends_on_turns"), as_of=g.get("as_of"), mem_dep=g.get("memory_dependent"),
            query=tr["retrieve"]["attributes"]["query"], retrieved=tr["retrieve"]["attributes"]["doc_ids"],
            mem_text=tr["memory_read"]["attributes"].get("text",""), raw=gen.get("raw_output"), cites=gen.get("citations"),
            cite_check=tr["cite_check"]["attributes"], trace_id=tr["turn"]["trace_id"]))
json.dump(recs, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(recs), "records")
