# DEVIATIONS.md — Group G03

None.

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
