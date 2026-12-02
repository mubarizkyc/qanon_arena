# DEVIATIONS.md — Group G03

No change to the fixed controls (model, documents, retrieval settings, budgets, training limits, seeds).
The secret test was run in reduced form; see "Secret test (reduced run)" below.

We did not change `harness/config.yaml` or any file in `harness/`. The GitHub
workflow's "Harness is unchanged" check compares `harness/` with the first commit.
The run manifests for all twelve dev runs record the same config hash
(`f1c935f7080e`), prompt hash (`20043fdea53f`) and corpus hash (`6e449a2a1669`),
with backend `hf`.

| Date | What we changed | Why | Which results it affects |
| --- | --- | --- | --- |
| — | No change to the fixed controls | — | — |

Notes (not deviations, listed for transparency):
- **Training and evaluation ran on Kaggle, not Colab.** The platform is not a fixed control. Every training setting fixed in the config was used as given: epochs, LoRA r/alpha/dropout, learning rate, max length, example limit and seed. See `MODEL_CARD.md`.
- **Mistaken M1 runs removed.** One M1+A0 dev run and one M1+A0 smoke run (seed 13 each) were made by mistake; our assigned memory type is M2. On 2 Dec 2026 we deleted their six files from `results/` and their mock entry from `results/accepted_smoke.json`. They produced no files in `traces/` and are not in the trace bundle. No M0 or M2 result was changed.

## Secret test (reduced run)

| Date | What we did | Why | Which results it affects |
| --- | --- | --- | --- |
| 2 Dec 2026 | Ran only our best version, **M2+A0**, with only seed **13**, on a **70-conversation sample** of the secret test (173 of 931 turns): the first 14 conversations of each type T1–T5, in file order. The brief asks for all four versions × three seeds on all 371 conversations. | We had about 5 GPU-hours left on Kaggle and no further training or evaluation budget. | `results/G03_M2+A0_test_s13.*`, `submission/G03_traces_test.jsonl.gz`. The other 301 conversations, other versions and seeds 42/2026 have no test answers. |
| 2 Dec 2026 | The sample was split into two halves of 35 conversations, run at the same time on the two T4 GPUs (`scripts/run_secret_test.sh`). `scripts/merge_secret_parts.py` concatenated their answer lines unchanged, in question order. Both halves' original files are kept in `results/secret_parts/`. | To use both GPUs. Answers do not depend on the split: memory is reset per conversation and the model is reseeded before every answer. | Same files. The merged `.json` lists both run ids, and its `wall_clock_s` (943 s) is the longer half. |

The secret questions were never used for training or tuning. Every answer comes from the unchanged harness evaluator with `--backend hf`, and the config, prompt and corpus hashes are the same as in the dev runs.
