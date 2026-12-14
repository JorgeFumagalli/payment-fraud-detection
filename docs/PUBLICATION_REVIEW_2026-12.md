# Audit and publication review — 2026-12-14

> **Draft research review — not a production or deployment claim.** This file separates historically published results from the subsequently audited experiments. The repository's current `src/` modules remain **legacy**. The recovered 29-feature supervised scripts are now staged in [`experiments/supervised/`](../experiments/supervised/), not yet wired as the default pipeline. No transaction-level input/output records are published.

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

### Supervised track (29 features; recovered source, original scores and full rerun)

| Model | Validation AP | Test AP | Test ROC-AUC | Test F2 |
|---|---:|---:|---:|---:|
| **Logistic Regression — selected on validation** | **0.6683** | **0.7520** | 0.8935 | 0.7317 |
| MLP (PyTorch) | 0.6597 | 0.7211 | 0.8882 | 0.7368 |
| XGBoost | 0.6297 | 0.6868 | 0.8802 | 0.7126 |
| Random Forest | 0.6258 | 0.6951 | 0.8907 | 0.7412 |

These historical figures have now been **recomputed from 758 transaction-level supervised predictions**. Source scripts `01_eda.py`, `02_feature_engineering.py`, and `03_supervised_learning.py` were recovered. With the original 3,199-row dataset, the 29-feature preprocessing was rerun successfully, yielding exactly 1,908 train / 533 validation / 758 test samples and the same test transaction IDs, labels, and ordering. The full supervised model training also completed successfully.

**Reproduction caveat (library/version sensitivity):** Logistic Regression produced test scores equal up to ~4e-12 and Random Forest scores were identical. PyTorch MLP scores showed small numerical differences but **no changes to binary predictions** (rerun AP **0.7209** vs historical **0.7211**). XGBoost selected a different hyperparameter combination in the current environment: rerun test AP **0.6748** vs historical **0.6868**, with **51 changed binary predictions**. The model selected on validation remained Logistic Regression (test AP **0.7520**, ROC-AUC **0.8935**, F2 **0.7317**). Differences must be acknowledged; full bitwise reproducibility across environments is **not** established.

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

- The **18- and 29-feature experiments are distinct**, but comparing the two transaction-level prediction CSVs established exactly **758/758 shared transaction IDs**, with **zero** date and chargeback-label disagreements. Both compare descriptively on the **same historical test rows**. Differences in features and training mean this is not a controlled algorithm-only comparison.
- Both the recovered 18-feature and 29-feature temporal designs avoid the legacy future-counting error in tested causal feature paths. The 29-feature preprocessing was rerun with original data and passed synthetic tests for same-timestamp exclusion, rolling-window history, future-row invariance, and label-invariance. The full 18-feature anomaly training has **not** been rerun here.
- Do **not** claim that this model was production deployed, achieved sub-100 ms inference, saved R$ 4.95M annually, reduced losses by 72.5%, or achieved a 1,723% ROI. Those legacy claims are not verified.
- The supplied prediction CSV contains transaction IDs; it and the raw data must **not** be committed publicly without establishing disclosure authorization.
- Recovered source scripts are staged for review, but the default `src/` pipeline and public README still require replacement. The draft deliberately **does not** publish raw or transaction-level data.
- The `has_cbk` label records chargebacks, not all confirmed fraud; **chargeback-label availability at actual decision time has not been independently verified**. The MLP internally uses a scaler fitted on the full outer training set, including observations reserved for early stopping, a methodological detail to improve in future runs.
- Historical chargeback incidence varies substantially between train (8.70%), validation (16.32%) and test (18.21%); a short 2019 window does not demonstrate current production robustness.

## Remaining release checks

1. **Completed:** recover the 29-feature scripts, rerun preprocessing and full supervised training, and reconcile supervised vs anomaly test identities.
2. **Open:** pin and document library versions; resolve the XGBoost reproducibility variation or transparently version historical vs rerun outputs.
3. **Open:** migrate the old `src/` pipeline to a clearly identified legacy area or replace it with the verified pipeline.
4. **Open:** stage audited anomaly scripts; add strict CI checks that fail on leakage/chronology/test failures.
5. **Open:** reconcile every public README, deployment claim and source license before the final merge; do not publish raw transactions or individual identifiers.

**Review status:** code and evidence staged in a **draft** pull request. The default branch remains unchanged; archived repositories remain untouched.
