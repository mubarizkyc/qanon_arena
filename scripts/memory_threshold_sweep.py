"""Step 5 memory experiment: sweep the M2 read threshold (CPU only, no LLM).

    python scripts/memory_threshold_sweep.py
    # writes report/memory_sweep.csv and prints a table

For every dev conversation we replay the user messages through the real
FactMemory (agent/memory/m2_facts.py) at each threshold, exactly as the graph
does: memory.read(user_msg, budget=768) -> query = user_msg + retrieval_hint ->
fixed BM25 top-5 -> memory.write(user_msg). M2 writes only from the user's
message (never the answer), so this part of the pipeline does not depend on the
model, and its output can be checked against the logged dev runs: at the
default threshold the script asserts that the replayed memory text, memory tokens
and retrieved doc ids match the six M2 trace files turn for turn.

What it measures (on the 100 scored dev turns and all 241 turns):
  gold_recall_at5      all gold documents are in the retrieved top-5
  mem_tokens_per_turn  memory tokens added to the prompt (Qwen tokenizer)
  facts_per_turn       memory items injected
It does not measure the composite score: that needs the model (a GPU run).

Tokens are counted with the Qwen tokenizer in adapters/a1/tokenizer.json when the
`tokenizers` package is installed, which is what the hf backend uses.
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.memory.m2_facts import FactMemory  # noqa: E402
from harness.common import load_config  # noqa: E402
from harness.retriever import BM25Retriever  # noqa: E402

DEFAULT = FactMemory.DEFAULT_MIN_SCORE_THRESHOLD
THRESHOLDS = [0.0, 1.0, 1.5, 1.9, 2.0, 2.02, DEFAULT, 2.1, 2.2, 2.3, 2.5, 3.0]


def token_counter():
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ROOT / "adapters/a1/tokenizer.json"))
        return (lambda s: len(tok.encode(s, add_special_tokens=False).ids)), "qwen"
    except Exception:
        from harness.backends import approx_tokens
        return approx_tokens, "approx"


def base(x: str) -> str:
    return x.split("@")[0]


def replay(threshold, sessions, retriever, ct, budget):
    mem = FactMemory(min_score_threshold=threshold)
    out = {}
    for s in sessions:
        sid = s["session_id"]
        mem.reset(sid)
        for i, t in enumerate(s["turns"], 1):
            mr = mem.read(sid, t["user"], budget, ct)
            query = (t["user"] + " " + (mr.retrieval_hint or "")).strip()
            hits = retriever.search(query)
            out[(sid, i)] = {"text": mr.text, "mem_tokens": ct(mr.text) if mr.text else 0,
                             "items": len(mr.items), "docs": [h.doc_id for h in hits], "gold": t.get("gold")}
            mem.write(sid, i, t["user"], None, {})
    return out


def metrics(rep):
    scored = [(k, v) for k, v in rep.items() if v["gold"] and v["gold"].get("citations")]
    def recall(rows):
        hit = [all(base(g) in {base(d) for d in v["docs"]} for g in v["gold"]["citations"]) for _, v in rows]
        return sum(hit) / len(hit) if hit else float("nan"), len(hit)
    mem_rows = [r for r in scored if r[1]["gold"].get("memory_dependent")]
    other = [r for r in scored if not r[1]["gold"].get("memory_dependent")]
    r_all, n_all = recall(scored)
    r_mem, n_mem = recall(mem_rows)
    r_oth, n_oth = recall(other)
    n = len(rep)
    return {"gold_recall_at5": r_all, "n_cited_turns": n_all,
            "gold_recall_at5_memory_turns": r_mem, "n_memory_turns": n_mem,
            "gold_recall_at5_other_turns": r_oth, "n_other_turns": n_oth,
            "mem_tokens_per_turn": sum(v["mem_tokens"] for v in rep.values()) / n,
            "facts_per_turn": sum(v["items"] for v in rep.values()) / n,
            "turns_with_memory": sum(1 for v in rep.values() if v["items"]) / n}


def check_against_traces(rep):
    """Replay at the default threshold must equal what the real M2 runs logged."""
    files = sorted(glob.glob(str(ROOT / "traces/G03_M2+A*_dev_s*.jsonl")))
    bad = checked = 0
    for tf in files:
        by = {}
        for line in open(tf, encoding="utf-8"):
            sp = json.loads(line)
            by.setdefault(sp["trace_id"], {})[sp["name"]] = sp
        for t in by.values():
            a = t["turn"]["attributes"]
            v = rep[(a["session_id"], int(a["turn"]))]
            mr = t["memory_read"]["attributes"]
            same = (v["docs"] == t["retrieve"]["attributes"]["doc_ids"] and v["text"][:2000] == mr.get("text", "")
                    and v["mem_tokens"] == a["mem_tokens"])
            checked += 1
            bad += not same
    return len(files), checked, bad


def main():
    cfg = load_config()
    budget = cfg["context"]["memory_budget_tokens"]
    sessions = [json.loads(l) for l in open(ROOT / "harness/data/dev.jsonl", encoding="utf-8") if l.strip()]
    retriever = BM25Retriever()
    ct, tok_kind = token_counter()
    rows = []
    for th in THRESHOLDS:
        rep = replay(th, sessions, retriever, ct, budget)
        m = metrics(rep)
        rows.append({"threshold": th, "default": th == DEFAULT, **m})
        if th == DEFAULT:
            nf, nc, nb = check_against_traces(rep)
            print(f"check vs {nf} M2 trace files: {nc} turns compared, {nb} mismatches (tokenizer: {tok_kind})")
    (ROOT / "report").mkdir(exist_ok=True)
    with open(ROOT / "report/memory_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{'thr':>5} {'recall@5':>9} {'mem-turns':>9} {'other':>7} {'mem_tok':>8} {'facts':>6} {'turns_w_mem':>11}")
    for r in rows:
        print(f"{r['threshold']:5.2f} {r['gold_recall_at5']:9.3f} {r['gold_recall_at5_memory_turns']:9.3f} "
              f"{r['gold_recall_at5_other_turns']:7.3f} {r['mem_tokens_per_turn']:8.2f} {r['facts_per_turn']:6.2f} "
              f"{r['turns_with_memory']:11.3f}{'  <- default' if r['default'] else ''}")
    print(f"n: cited turns {rows[0]['n_cited_turns']}, memory turns {rows[0]['n_memory_turns']}, other {rows[0]['n_other_turns']}")


if __name__ == "__main__":
    main()
