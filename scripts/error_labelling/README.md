# How ERRORS.csv was built (Step 4, item 5)

The scripts only read `results/`, `traces/` and `harness/data/dev.jsonl`. Run them from the repository root with a scratch folder `W`:

```bash
W=/tmp/errlab; mkdir -p $W
python scripts/error_labelling/evidence.py . $W/evidence.json      # failed scored turns + gold + trace spans
python scripts/error_labelling/ctx.py . $W/evidence.json           # rebuild BM25 context; checks doc ids match the traces
(cd $W && python "$OLDPWD/scripts/error_labelling/classify2.py" evidence.json)   # rule-based E1–E8 per turn
(cd $W && python "$OLDPWD/scripts/error_labelling/select.py")      # 15 per version, distinct turns, earliest seed first
(cd $W && python "$OLDPWD/scripts/error_labelling/write_errors.py" picked.json "$OLDPWD/ERRORS.csv")
```

- **Rules,** first match wins:
  1. E6: should have abstained but answered.
  2. E8: citation is not a corpus id.
  3. E3: the needed turn-1 fact never reached the query. E7 is added when the bot also said it was not sure.
  4. E1: the gold document is not in the top-5.
  5. E5: the gold document was retrieved but a different provision was cited.
  6. E2: the right section was cited with the wrong amendment.
  7. E1: the right judgment was retrieved, but not the chunk with the answer.
- **Left out:** turns that fit no code cleanly (marked AMBIG).
- **Checked by hand:** all 60 rows. `write_errors.py` also verifies each "dropped" or "not retrieved" claim against the `cite_check` span.
