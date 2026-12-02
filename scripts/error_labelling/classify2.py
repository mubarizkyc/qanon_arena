import json, re, sys, collections
recs = json.load(open(sys.argv[1], encoding="utf-8"))
WELL = re.compile(r"^[A-Z]+-[0-9A-Za-z]+(@[0-9-]+)?$")
b = lambda x: x.split("@")[0]
def secnum(c): return c.split("-",1)[1].split("@")[0]
def classify(r):
    gold = [b(g) for g in (r["gold_cites"] or [])]
    ret = {b(d) for d in r["retrieved"]}
    cites = r["cites"] or []
    gold_ret = all(g in ret for g in gold) if gold else None
    cited_gold = any(b(c) in gold for c in cites)
    malformed = [c for c in cites if not WELL.match(c)]
    ungr = [c for c in cites if WELL.match(c) and b(c) not in ret]
    kw_ans = all(r["kw_in_ans"].values()) if r["kw_in_ans"] else None
    kw_ctx = all(r["kw_in_ctx"].values()) if r["kw_in_ctx"] else None
    t, dep, m0 = r["turn"], r["depends"] or [], r["config"].startswith("M0")
    out_win = m0 and any(d < t - 2 for d in dep)
    need = [secnum(g) for g in gold if not g.startswith("SHC")]
    if r["family"] == "T3" and r["prev_users"]:
        mt = re.search(r"matter about (.+?)\.", r["prev_users"][0]); need = [mt.group(1)] if mt else need
        fact_in_q = all(n.lower() in r["query"].lower() for n in need) if need else None
    else:
        fact_in_q = all(re.search(rf"\b{re.escape(n)}\b", r["query"], re.I) for n in need) if need else None
    mem_lost = bool(r["mem_dep"] and need and not fact_in_q and (out_win or not m0))
    ev = f"gold={'/'.join(gold) or 'none'}; retrieved={'/'.join(dict.fromkeys(r['retrieved']))}; cited={'/'.join(cites) or 'none'}"
    extra = []
    if ungr: extra.append(f"cited {'/'.join(ungr)} which was not retrieved (ungrounded; removed by cite_check)")
    if r["correct"] == "1" and not malformed: extra.append(f"keyword scorer marked it correct because {r['kw']} appears as a substring elsewhere in the answer")
    if r["family"] == "T4" and r["config"].startswith("M2") and need and (not gold_ret or not cited_gold):
        extra.append(f"M2 memory held 'section {need[0]}' without the Act name, so the retrieval hint was ambiguous")
    X = ("; " + "; ".join(extra)) if extra else ""
    if r["abst_exp"]=="1" and r["abstained"]=="0":
        return "E6","", f"Provision does not exist in corpus; gold is abstain but bot answered from a different Act{X}; {ev}"
    if malformed:
        sec = "E1" if (r["correct"]=="0" and gold_ret is False) else ""
        return "E8", sec, f"Citation {malformed[0][:45]!r} is not a corpus doc id; dropped by cite_check; answer correct={r['correct']}{X}; {ev}"
    if r["abstained"]=="1":
        if mem_lost:
            return "E3","E7", f"Said not sure: fact {need} from turn {dep} was outside the 2-turn window and absent from the query; gold doc not retrieved{X}; {ev}"
        if gold_ret is False:
            return "E1","E7", f"Said not sure; gold doc not in top-5{X}; {ev}"
        return "E7","", f"Said not sure although gold doc was retrieved (keyword in context={kw_ctx}){X}; {ev}"
    if mem_lost:
        return "E3", "E1" if gold_ret is False else "", f"Fact {need} from turn {dep} was not in the window/memory or query; answered a different provision{X}; {ev}"
    if gold_ret is False:
        return "E1","", f"Gold doc not in top-5{X}; {ev}"
    if gold and not cited_gold:
        return "E5","", f"Gold doc was retrieved but bot cited a provision that does not answer the question{X}; {ev}"
    if r["family"]=="T4" and kw_ans is False:
        if kw_ctx: return "E2","", f"Cited the right section but gave the wrong latest amendment (gold year {r['kw']} was in the retrieved text){X}; {ev}"
        return "E2","E1", f"Cited the right section but gave the wrong latest amendment; the chunk with the gold amendment note ({r['kw']}) was not retrieved{X}; {ev}"
    if r["family"]=="T2" and kw_ans is False and not kw_ctx:
        return "E1","", f"Right judgment retrieved but not the chunk containing {[k for k,v in r['kw_in_ctx'].items() if not v]}; answer gives a different outcome/provisions{X}; {ev}"
    return "AMBIG","", ev
for r in recs: r["code"], r["code2"], r["note"] = classify(r)
json.dump(recs, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
c = collections.Counter((r["config"], r["code"]) for r in recs)
for cfg in sorted({r["config"] for r in recs}): print(cfg, {k[1]: v for k, v in sorted(c.items()) if k[0]==cfg})
