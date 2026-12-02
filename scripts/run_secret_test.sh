#!/usr/bin/env bash
# Secret test, best version only (M2+A0, seed 13), split across 2 GPUs (Kaggle 2 x T4).
#   bash scripts/run_secret_test.sh /path/to/secret_test_questions.jsonl
#
# Conversations are split in two halves; each half runs in its own copy of the repo on its
# own GPU, so the two runs' output files cannot overwrite each other. The answers equal a
# single run: memory is reset per conversation and the backend reseeds before every answer.
# Afterwards both runs' unchanged files are kept in results/secret_parts/, and
# scripts/merge_secret_parts.py concatenates them, in question order, into
# results/G03_M2+A0_test_s13.pred.jsonl (+ .json).
set -euo pipefail
Q="$(realpath "${1:?usage: run_secret_test.sh <secret_test_questions.jsonl>}")"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(dirname "$REPO")/secret_run"
rm -rf "$WORK"; mkdir -p "$WORK"

N=$(grep -c . "$Q"); HALF=$(( (N + 1) / 2 ))
grep . "$Q" > "$WORK/q_all.jsonl"   # drop blank lines; no pipe, so no SIGPIPE under pipefail
sed -n "1,${HALF}p" "$WORK/q_all.jsonl" > "$WORK/q_part1.jsonl"
sed -n "$((HALF + 1)),\$p" "$WORK/q_all.jsonl" > "$WORK/q_part2.jsonl"
echo "conversations: $N  ->  part1 $(wc -l < "$WORK/q_part1.jsonl"), part2 $(wc -l < "$WORK/q_part2.jsonl")"

for P in 1 2; do  # clean copies of the code (no old results/traces)
  mkdir -p "$WORK/repo$P"
  (cd "$REPO" && tar --exclude=.git --exclude=results --exclude=traces --exclude=submission --exclude=adapters -cf - .) \
    | tar -xf - -C "$WORK/repo$P"
done

run_part() {
  (cd "$WORK/repo$1" && CUDA_VISIBLE_DEVICES=$2 python -m harness.evaluate --group G03 --memory M2 --adapter A0 \
      --split test --questions "$WORK/q_part$1.jsonl" --seed 13) > "$WORK/part$1.log" 2>&1
  echo "part $1 finished (log $WORK/part$1.log)"
}
run_part 1 0 &
sleep 3   # distinct start second -> distinct run_id and trace file name
run_part 2 1 &
wait

mkdir -p "$REPO/results/secret_parts/part1" "$REPO/results/secret_parts/part2" "$REPO/traces"
for P in 1 2; do
  cp "$WORK/repo$P"/results/G03_M2+A0_test_s13.* "$REPO/results/secret_parts/part$P/"
  for T in "$WORK/repo$P"/traces/G03_M2+A0_test_s13_*.jsonl; do
    cp "$T" "$REPO/traces/$(basename "$T" .jsonl)_part$P.jsonl"
  done
done
cd "$REPO"
python scripts/merge_secret_parts.py "$Q"
python -m harness.trace_export --group G03 --split test
