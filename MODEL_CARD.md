# MODEL_CARD.md — Group G03, training type A1 (QLoRA SFT)

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | https://drive.google.com/file/d/19wwMIUyUeUZlTStmrSXfJtMSfaK6h3OY/view?usp=sharing (extract into `adapters/` to get `adapters/a1/`) |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from `harness/config.yaml`) |
| Method | QLoRA SFT (A1). No DPO. |
| Adapter hash (run manifest `adapter_hash`) | `49f6f74d291f` (same in all six A1 dev manifests) |
| Adapter format | Unmerged PEFT LoRA, `adapter_model.safetensors` (126 MB), PEFT 0.21.2 |
| Training notebook | `notebooks/finetune_qlora.ipynb` (Kaggle), guide in `notebooks/KAGGLE_TRAINING_GUIDE.md` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on `harness/data/train.jsonl` (default `--limit` = `max_train_examples` = 2000) |
| Number of SFT examples | 1851. Rebuilt locally on 2 Dec 2026 with the unchanged harness tool. This matches the loss plot: ceil(1851 / 8) × 2 epochs = 464 optimiser steps, and the plot's last logged step is ~460. |
| Prompt format | The bot's exact prompt with the M0 2-turn window, so the adapter is memory-agnostic and works with both M0 and M2. |
| Leakage check | `python -m harness.leakage_check data_sft.jsonl` → `OK: no overlap with evaluation questions.` |
| A2 only: number of preference pairs | n/a (A1) |
| A2 only: how the rejected answers were made | n/a (A1) |

## Settings (must match harness/config.yaml)
| Setting | Value | Source |
| --- | --- | --- |
| Epochs | 2 | `config.yaml` → notebook `num_train_epochs=T["epochs"]` |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 | `config.yaml`; confirmed in `adapters/a1/adapter_config.json` |
| LoRA target modules | q, k, v, o, gate, up, down projections | `adapter_config.json` |
| Learning rate (SFT) | 2e-4, cosine schedule, warmup ratio 0.03 | notebook cell 14 |
| Batch | per-device 1 × gradient accumulation 8 (effective 8) | notebook cell 14 |
| Precision | 4-bit NF4 base with double quantisation, fp16 compute (T4 has no bf16). Trainable LoRA weights kept in fp32 because TRL 0.29 casts them to bf16 by default. | notebook cells 12–14 |
| Loss | completion-only (assistant answer tokens only) | notebook cell 14 |
| DPO beta and learning rate (A2) | n/a | |
| Max sequence length | 2048 | `config.yaml` |
| Seed | 13 (first of the fixed seeds) | notebook cell 9 |

None of the fixed controls in `harness/config.yaml` were changed. Batch size, schedule and precision are not fixed by the config, so they are not deviations.

## Cost
Training and evaluation are reported separately. Both ran on Kaggle with **2 × NVIDIA Tesla T4 (16 GB each)** attached.

**Training (A1 SFT)**
| Item | Value |
| --- | --- |
| GPU | 2 × NVIDIA Tesla T4 attached. When more than one GPU is present, the notebook pins `CUDA_VISIBLE_DEVICES=0`, so training ran on one T4. |
| Training time (wall clock) | 6 h 41 min (24,060 s) |
| GPU-hours | 13.37 allocated (2 GPUs × 6.68 h), of which 6.68 on the one GPU that trained |
| Peak VRAM | not recorded |

**Development evaluation (not training)**
| Item | Value |
| --- | --- |
| Workload | 12 runs: 4 versions × 3 seeds, 100 sessions each |
| Total session runtime | 31,238.5 s (8 h 40 min 38.5 s) |
| GPU-hours | about 17.35 allocated (2 GPUs × 8.68 h); the hf backend loads the model with `device_map="auto"` |
| Per-run wall clock (run manifests, mean of 3 seeds) | M0+A0 2,921 s · M0+A1 2,585 s · M2+A0 2,345 s · M2+A1 2,459 s. Sum over 12 runs: 30,932 s; the remaining ~306 s is setup. |

## Training curve
![SFT training loss](results/sft_loss.png)

The training loss drops from about 1.18 at step 10 to about 0.3 by step 30. It then falls slowly to about 0.1–0.15 by the end (about 460 steps). There was no held-out loss: the notebook does not run evaluation during training.

## Results on the practice set (dev, mean of 3 seeds, 95% bootstrap CI)
| Version | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall | Tokens/turn |
| --- | --- | --- | --- | --- | --- | --- |
| M0+A0 | 62.36 [55.08, 69.36] | 0.65 | 0.52 | 0.62 | 0.32 | 1697 |
| M0+A1 | 59.38 [54.10, 64.73] | 0.53 | 0.48 | 1.00 | 0.08 | 1607 |
| M2+A0 | 90.47 [85.21, 94.52] | 0.86 | 0.89 | 0.97 | 0.85 | 1420 |
| M2+A1 | 86.79 [81.58, 92.07] | 0.80 | 0.87 | 1.00 | 0.76 | 1391 |

Training effect (A1, averaged over both memory settings): **−3.16 points**, 95% CI [−7.47, +1.16]. The interval includes zero, so this is not a significant drop. Numbers come from `harness.summarize` over the 12 M0/M2 dev runs (see `report/dashboard_data.csv`).

What training changed (dev traces):
- **Abstention improved.** The base model said "I am not sure" on 22–23 answerable turns per seed (M0+A0). A1 never does, and abstain F1 reaches 1.00.
- **Ungrounded citations rose sharply.** The citation checker removed a citation on 33.2% of M0+A1 turns and 29.2% of M2+A1 turns. Without training the figures are 5.5% (M0+A0) and 1.1% (M2+A0). The checker drops these citations before scoring, so they never reach the user, but those answers then have no valid citation.
- **Without memory, A1 guesses instead of abstaining.** On M0+A1 T3 failures the model often cites a frequent training-set section that was not retrieved: PPC-337E (10 turns), PPC-337F (9) or PPC-361 (7).

## Secret test
The A1 adapter was **not** run on the secret test. With the remaining GPU budget, only the best version, M2+A0 (no adapter), was run on a 70-conversation sample (see `DEVIATIONS.md`).

## Known failure cases
All from `ERRORS.csv` (seed 13). Evidence comes from the trace's `retrieve`, `generate` and `cite_check` spans.

| Version | Session / turn | Code | What happened |
| --- | --- | --- | --- |
| M0+A1 | DEV-T3-0042 t5 | E3 (+E1) | The offence ("waiver or compounding of offences") was given in turn 1, outside the 2-turn window. Retrieval missed PPC-338E. The model answered "Section 361 … (Kidnapping or abducting a woman or girl)" and cited PPC-361, which was not retrieved; the checker removed it. |
| M2+A1 | DEV-T4-0063 t5 | E5 | PPC-132 and CA-132 were both retrieved. The model cited CA-132 (Contract Act) instead of PPC-132. M2 memory had stored "section 132" without the Act's name. |
| M2+A1 | DEV-T4-0065 t5 | E2 | The model cited the right section (CPC-104), but its "most recent amendment" was the Federal Laws (Revision and Declaration) Ordinance, not the 2016 Act. The 2016 note was in the retrieved text. |
| M2+A1 | DEV-T3-0041 t5 | E5 | Gold PPC-86 was the top retrieved document. The model cited PPC-101, which was not retrieved. The keyword scorer still marked the turn correct, because the keyword "86" appears inside "1860". |
| M0+A1 | DEV-T1-0010 t1 | E1 | For "Which section … deals with hurt?", BM25 returned the 337-series sections but not PPC-332. The model cited PPC-336, which was not retrieved. |

## Intended use and limitations
- This is a student research prototype for AI-4016. **It is not legal advice.**
- It is trained only on the instructor's training split, which covers seven Pakistani Acts and Sindh High Court judgments. It is not meant for any other jurisdiction or document set.
- It was trained once with seed 13. The three evaluation seeds vary decoding only, so seed-to-seed spread does not measure training variance.
