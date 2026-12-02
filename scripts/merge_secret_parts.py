"""Join the two halves of the secret-test run into one results file set.

    python scripts/merge_secret_parts.py <secret_test_questions.jsonl>

Reads results/secret_parts/part{1,2}/G03_M2+A0_test_s13.{pred.jsonl,json} exactly as
harness.evaluate wrote them and writes results/G03_M2+A0_test_s13.pred.jsonl (the answer
lines copied unchanged, in question-file order) and a .json manifest that lists both runs.
It refuses to write anything if a turn is missing, duplicated or out of order.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEM = "G03_M2+A0_test_s13"


def main():
    qfile = Path(sys.argv[1])
    expected = [(s["session_id"], i) for s in map(json.loads, filter(str.strip, qfile.open(encoding="utf-8")))
                for i in range(1, len(s["turns"]) + 1)]
    lines, manifests = [], []
    for part in (1, 2):
        d = ROOT / "results/secret_parts" / f"part{part}"
        lines += [l for l in (d / f"{STEM}.pred.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        manifests.append(json.loads((d / f"{STEM}.json").read_text(encoding="utf-8")))
    got = [(json.loads(l)["session_id"], json.loads(l)["turn"]) for l in lines]
    if got != expected:
        missing = sorted(set(expected) - set(got))[:5]
        sys.exit(f"refusing to merge: {len(got)} answers vs {len(expected)} expected turns; first missing {missing}")
    for k in ("config_hash", "prompt_hash", "corpus_hash", "backend", "adapter_hash", "config", "seed", "split"):
        if manifests[0].get(k) != manifests[1].get(k):
            sys.exit(f"refusing to merge: parts differ in {k}")

    (ROOT / f"results/{STEM}.pred.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    m = dict(manifests[0])
    m.update(run_id=[x["run_id"] for x in manifests], n_sessions=sum(x["n_sessions"] for x in manifests),
             wall_clock_s=max(x["wall_clock_s"] for x in manifests),
             note="Two halves of the question file run in parallel on two GPUs (results/secret_parts/); "
                  "answers concatenated unchanged in question order. wall_clock_s is the longer half.")
    (ROOT / f"results/{STEM}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"merged {len(lines)} answers from {m['n_sessions']} conversations -> results/{STEM}.pred.jsonl")


if __name__ == "__main__":
    main()
