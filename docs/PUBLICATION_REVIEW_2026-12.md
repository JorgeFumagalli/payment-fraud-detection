# Audit and publication review — 2026-12-14

> **Draft research review — not a production or deployment claim.** This file separates historically published results from the subsequently audited experiments. The repository's current `src/` modules remain **legacy** and have not yet been replaced with a reproducible 29-feature pipeline.

## Why a revision is necessary

Inspection of the current legacy pipeline identified:
- Random train/test splitting rather than a chronological holdout.
- Training entity chargeback-rate aggregates that include each training observation's own target, a form of **target leakage**.
- A 24-hour velocity count that can include future transactions.
- Model selection using the test ROC-AUC.
- Financial and production claims in the existing README for which adequate evidence was not supplied.

The old numerical results should not be treated as a validated benchmark.

## Later, time-aware experiments

Target: `has_cbk` (chargeback label); **not** proof of confirmed fraudulent intent. Execution records report **3,199** records with chronological splits of **1,908 train / 533 validation / 758 test**. The positive-class frequency in the audited anomaly test is **138/758 = 18.21%**. Historical period: November–December 2019.

### Supervised track (29 features; execution-log evidence)

| Model | Validation AP | Test AP | Test ROC-AUC | Test F2 |
|---|---:|---:|---:|---:|
| **Logistic Regression — selected on validation** | **0.6683** | **0.7520** | 0.8935 | 0.7317 |
| MLP (PyTorch) | 0.6597 | 0.7211 | 0.8882 | 0.7368 |
| XGBoost | 0.6297 | 0.6868 | 0.8802 | 0.7126 |
| Random Forest | 0.6258 | 0.6951 | 0.8907 | 0.7412 |

These figures are **from execution logs only**. The final 29-feature scripts and supervised per-transaction predictions have not been independently reproduced as part of this review.

### Anomaly-detection track (18 features; individually audited test predictions)

| Model | Validation AP | Test AP | Test ROC-AUC | Test F2 |
|---|---:|---:|---:|---:|
| **One-Class Autoencoder — selected on validation** | **0.6294** | 0.6649 | 0.8667 | 0.7297 |
| Isolation Forest | 0.6244 | **0.6674** | **0.8814** | **0.7402** |
| Unsupervised Autoencoder | 0.6130 | 0.6188 | 0.8740 | 0.6915 |

Metrics were recomputed from **758 individual predictions** and match the exported reports, including thresholds and all confusion matrix cells. The selected One-Class AE on the test set produced **TP 108, FP 80, FN 30, TN 540**.

The historical `Unsup04.py` incorrectly chose its final winner by **test** AP. The research correction is to choose the **One-Class AE by validation AP**, then report its test result. The higher observed test AP of Isolation Forest (difference 0.00251) must not retroactively determine the winner.

Isolation Forest and Unsupervised AE train without target labels; One-Class AE selects `has_cbk=0` training cases and is therefore **label-informed one-class learning**, not strictly unsupervised. All three use labeled validation data for thresholds.

## Limits, reproducibility and publication safety

- The **18- and 29-feature experiments are distinct**. Same test size does **not** establish identical individual transactions. A controlled comparison still needs supervised transaction IDs and source code.
- The recovered 18-feature temporal recurrence logic passed synthetic causality tests. An end-to-end rerun with the original dataset was **not performed**.
- Do **not** claim that this model was production deployed, achieved sub-100 ms inference, saved R$ 4.95M annually, reduced losses by 72.5%, or achieved a 1,723% ROI. Those legacy claims are not verified.
- The supplied prediction CSV contains transaction IDs; it and the raw data must **not** be committed publicly without establishing disclosure authorization.
- A proposed full replacement README, corrected anomaly scripts, and a scientific methodology note have been prepared separately for review. This draft PR deliberately **does not** replace the legacy code or publish transaction-level records.

## Remaining release checks

1. Recover and audit the final 29-feature scripts and supervised test predictions.
2. Verify test row identity and data/model provenance.
3. Migrate the old `src/` pipeline to a clearly identified legacy area or replace it with the verified pipeline.
4. Add strict CI checks that fail on leakage/chronology/test failures.
5. Reconcile every public README, deployment claim and source license before the final merge.

**Review status:** documentation-only staging. No archived repositories are modified.
