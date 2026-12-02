import json, sys
sys.path.insert(0, sys.argv[1])
from harness.retriever import BM25Retriever
from harness.common import norm_text
recs = json.load(open(sys.argv[2], encoding="utf-8"))
ret = BM25Retriever(); cache = {}; mism = 0
for r in recs:
    q = r["query"]
    if q not in cache: cache[q] = ret.search(q)
    hits = cache[q]
    r["rebuilt_match"] = [h.doc_id for h in hits] == r["retrieved"]
    mism += not r["rebuilt_match"]
    ctx = norm_text(" ".join(h.text for h in hits))
    r["kw_in_ctx"] = {kw: any(norm_text(a) in ctx for a in kw.split("|")) for kw in (r["kw"] or [])}
    try: ans = json.loads(r["raw"]).get("answer", "")
    except Exception: ans = r["raw"] or ""
    r["answer"] = ans
    r["kw_in_ans"] = {kw: any(norm_text(a) in norm_text(ans) for a in kw.split("|")) for kw in (r["kw"] or [])}
json.dump(recs, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("records", len(recs), "retrieval mismatches", mism)
