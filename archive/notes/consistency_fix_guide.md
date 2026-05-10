# Consistency Fix Guide — For Claude Code

Apply these 6 fixes to align all docs with the updated CLAUDE.md.
CLAUDE.md is now the authoritative source of truth for all specs.

---

## Fix 1 — 🔴 CRITICAL: requirements.txt missing 4 packages

File: `requirements.txt`

Add this block before the Testing section:

```
# Scientific / stats (C3P percentile curves, CTGAN validation, feature engineering)
numpy==1.26.4
pandas==2.2.1
scipy==1.12.0
scikit-learn==1.4.1
```

These are needed by:
- `c3p_miner.py` — numpy arrays for percentile curves, math.log2
- `ctgan_augmenter.py` — scikit-learn for AUC calculation in adversarial validation
- `features.py` — pandas for feature DataFrames
- `anomaly_scorer.py` — numpy for percentile rank computation

Priority: Fix BEFORE Phase 2 starts (Guri needs pandas/numpy for feature engineering).

---

## Fix 2 — 🟡 docs/COMMANDS.md: log_generator command stale

File: `docs/COMMANDS.md`

Find:
```
python /app/scripts/log_generator.py --users 50 --duration 300 --anomaly-rate 0.05
```

Replace with:
```
python /app/scripts/log_generator.py synthetic --users 50 --duration 300 --anomaly-rate 0.05
```

The `synthetic` subcommand was added during Phase 1 implementation.
Apply this change to every instance of the log_generator command in the file.

---

## Fix 3 — 🟡 docs/PHASES.md: CTGAN description contradicts CLAUDE.md

File: `docs/PHASES.md`

Find any text saying CTGAN "generates synthetic anomalous sessions" or describes CTGAN
as training augmentation.

Replace with:
```
ctgan_augmenter.py — adversarial validation only. Fits CTGAN on normal training
feature vectors (flattened [n, 250]), generates synthetic samples, then trains a
binary classifier (real vs synthetic) to measure distributional coverage (target
AUC ≈ 0.5). Never used for training augmentation. Never called from trainer.py.
Called from evaluation scripts only.
```

Key point: CTGAN fits on NORMAL data, not anomalous. It validates data quality,
it does not augment training data.

---

## Fix 4 — 🟡 docs/PHASES.md: CERT adapter listed as future work but already built

File: `docs/PHASES.md`

Find any reference to the CERT adapter being "to be built" in Phase 4.

Mark it as DONE. Example:
```
✅ DONE (Task 1.3) — CERT r4.2 adapter built and merged to master.
The adapter produces identical JSON schema to the synthetic generator.
Spark and the model do not know which source is active.
```

Also update the corresponding line in CLAUDE.md Dataset Strategy section if not
already done (the current CLAUDE.md still says "to be built by Giovanni in Phase 4").

---

## Fix 5 — 🔵 docs/SCHEMAS.md: env vars section incomplete

File: `docs/SCHEMAS.md`

Add a note at the top of the env vars section:

```
> **NOTE:** CLAUDE.md is now the authoritative reference for all environment variables.
> This file may be incomplete. See CLAUDE.md "Environment Variables" section for the
> full list including: LSTM_NUM_LAYERS, LSTM_DROPOUT, LSTM_BIDIRECTIONAL, TRAIN_*,
> C3P_*, CTGAN_*, ANOMALY_NORMALIZATION, MLFLOW_EXPERIMENT_NAME, MLFLOW_RUN_PREFIX,
> DATA_RAW_NORMAL_PATH, DATA_RAW_ANOMALOUS_PATH.
```

Alternatively, copy the full env vars block from CLAUDE.md into SCHEMAS.md to keep
both in sync. Either approach works — the important thing is that developers don't
use stale env var names.

---

## Fix 6 — 🔵 docs/PHASES.md: Phase 4 test tasks incomplete

File: `docs/PHASES.md`

The Phase 4 test section only lists: test_data_preparation.py, test_model_architecture.py,
test_shap_explainer.py, test_llm_explainer.py.

Add the missing test tasks and branch names:

```
| TEST: test_anomaly_scorer.py   | Giovanni | dev1-tests-models |
| TEST: test_c3p_miner.py        | Giovanni | dev1-tests-models |
| TEST: test_ctgan_augmenter.py  | Giovanni | dev1-tests-models |
| TEST: test_ensemble.py         | Giovanni | dev1-tests-models |
```

These tests are required per CLAUDE.md "Required tests per module" table.
Giovanni owns all test files.

---

## Verification checklist after applying all fixes

After making all changes, verify:

- [ ] `requirements.txt` includes numpy, pandas, scipy, scikit-learn
- [ ] Every `log_generator.py` command in docs/ includes `synthetic` subcommand
- [ ] No doc describes CTGAN as "training augmentation" — it's "adversarial validation only"
- [ ] No doc says CTGAN fits on "anomalous" data — it fits on "normal" data
- [ ] CERT adapter marked as done, not future work
- [ ] SCHEMAS.md points to CLAUDE.md as authoritative for env vars
- [ ] PHASES.md Phase 4 lists all 8 test files from CLAUDE.md test matrix
- [ ] CLAUDE.md Dataset Strategy section: update CERT adapter status if still says "to be built"
