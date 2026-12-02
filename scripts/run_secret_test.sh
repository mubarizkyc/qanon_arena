#!/usr/bin/env bash
# Quick pass on the secret test with our best version only: M2+A0, seed 13.
# No adapter needed. The secret file has no gold answers, so nothing is scored locally.
#   bash scripts/run_secret_test.sh /path/to/secret_test_questions.jsonl
set -euo pipefail
Q="${1:?usage: run_secret_test.sh <secret_test_questions.jsonl>}"

CUDA_VISIBLE_DEVICES=0 python -m harness.evaluate --group G03 --memory M2 --adapter A0 \
    --split test --questions "$Q" --seed 13 2>&1 | tee secret_M2+A0.log

python -m harness.trace_export --group G03 --split test
ls -la results/*_test_*
