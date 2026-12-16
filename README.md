# Fraud & Chargeback Detection — Time-Aware ML and Anomaly Detection

**Portfolio case study | Python · scikit-learn · PyTorch · fraud analytics · temporal validation · anomaly detection**

This is a retrospective experiment on payment transactions with a binary `has_cbk` (*chargeback*) target. **Chargeback is the available label; it must not automatically be interpreted as confirmed criminal fraud.** This repository documents an evolution from an older baseline with methodological weaknesses to separate, time-aware supervised and anomaly-detection experiments.

> **Research status (16 Dec 2026):** The seven models' test metrics have been independently recomputed from per-transaction scores on the **same 758 transactions**. The full 29-feature supervised pipeline was rerun with the original data: Logistic Regression and Random Forest scores reproduced, MLP differed slightly, and XGBoost was environment-sensitive. No results establish production deployment, realized financial savings or ROI. This branch is a **review candidate**, not the released default pipeline. See [audit and reproducibility notes](docs/PUBLICATION_REVIEW_2026-12.md), [publication gates](docs/RELEASE_GATES_2026-12.md) and [research training version manifest](requirements-research-train.txt).

## Research question

Can behavioral transaction history and anomaly detection help rank and identify transactions that later receive a chargeback label, while respecting information available at scoring time?

## Dataset and evaluation

- **3,199** historical transaction records (November–December 2019), as reported in execution records.
- Chronological segmentation: **1,908 train / 533 validation / 758 test**; the final test period runs from **2019-11-29** to **2019-12-01** in the audited anomaly results.
- The audited anomaly test contains **138 chargebacks and 620 non-chargebacks** (18.21% positive class).
- **Average Precision (AP)** is the ranking metric for model selection on validation; **F2** determines each classification threshold on validation; the test is reserved for final descriptive evaluation.
- The supervised and anomaly experiments use **29 versus 18 engineered features**, respectively. Their test sets were **matched one-to-one by all 758 transaction IDs** with no date or label disagreements. This permits a descriptive same-sample comparison, **not an algorithm-only causal comparison** of methods trained on different feature sets.

## Track A — Supervised classification (29 features)

The subsequent time-aware run evaluated Logistic Regression, Random Forest, XGBoost and a PyTorch MLP. The following historical test scores were **independently recomputed from transaction-level predictions**; a complete supervised training rerun also confirmed the selected Logistic Regression result:

| Model | Validation AP | Test AP | Test ROC-AUC | Test Precision | Test Recall | Test F2 |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression — selected on validation** | **0.6683** | **0.7520** | **0.8935** | 0.5022 | 0.8261 | 0.7317 |
| MLP (PyTorch) | 0.6597 | 0.7211 | 0.8882 | 0.5385 | 0.8116 | 0.7368 |
| XGBoost | 0.6297 | 0.6868 | 0.8802 | 0.4013 | 0.8841 | 0.7126 |
| Random Forest | 0.6258 | 0.6951 | 0.8907 | 0.4502 | 0.8841 | 0.7412 |

The model was chosen by **validation AP**, not by maximizing a metric on the test. The final Logistic Regression threshold reported from validation was **0.5291**. Its test confusion matrix was TN 507 / FP 113 / FN 24 / TP 114.

**Verification status:** the recovered source lives in [`experiments/supervised/`](experiments/supervised/). The 29-feature pipeline was rerun on the original dataset with exactly 1,908 train, 533 validation and 758 test rows. The selected Logistic Regression reproduced test AP **0.7520**, ROC-AUC **0.8935** and F2 **0.7317**. Random Forest scores also reproduced. MLP rerun AP was **0.7209** (historical **0.7211**) with identical binary decisions. The XGBoost hyperparameter search selected a different configuration, with rerun AP **0.6748** (historical **0.6868**) and **51** changed binary decisions. These are historical benchmarks, not performance guarantees.

## Track B — Anomaly detection (18 features)

The recovered scripts `Unsup03.py` and `Unsup04.py` use historical recurrence counts, chronological train/validation/test splits, and a scaler fitted on training data. Methods:

- **Isolation Forest:** trained without chargeback labels.
- **Unsupervised Autoencoder (U-AE):** trained on all training instances without label filtering.
- **One-Class Autoencoder (OC-AE):** trained only on **training records labeled as normal** (`has_cbk=0`). This makes the approach *label-informed one-class learning*, not a fully unsupervised procedure.

| Model | Validation AP | Test AP | Test ROC-AUC | Test Precision | Test Recall | Test F2 |
|---|---:|---:|---:|---:|---:|---:|
| **One-Class AE — selected on validation** | **0.6294** | 0.6649 | 0.8667 | 0.5745 | 0.7826 | 0.7297 |
| Isolation Forest | 0.6244 | **0.6674** | **0.8814** | 0.5759 | **0.7971** | **0.7402** |
| Unsupervised AE | 0.6130 | 0.6188 | 0.8740 | 0.5200 | 0.7536 | 0.6915 |

The **One-Class AE** is the prespecified selection by **validation AP**. Although Isolation Forest has slightly higher *observed test* AP (difference **0.00251**), test performance must not retroactively change the selected model. A paired exploratory bootstrap of the AP difference (IF minus OC-AE) produced a 95% percentile interval of **[-0.0445, +0.0517]**; this does not establish robust superiority.

*Historical anomaly AP figure is not distributed in this review branch; the audited aggregate metrics are shown in the table above.*

The selected One-Class AE has **TP 108, FP 80, FN 30, TN 540** on the 758 test cases.

*Historical confusion-matrix image is not distributed in this review branch; the four audited confusion-matrix cells are stated above.*

**Verification status:** AP, PR-AUC, ROC-AUC, confusion matrices, F1 and F2 were recomputed directly from the supplied 758 per-transaction test scores and matched the aggregate results. The historical anomaly track's supplied individual test scores and aggregate metrics were independently reconciled. **A separate private seven-model local rerun was completed on 16 December 2026 using the reconstructed 18-feature preprocessing**, with new aggregate metrics held outside the repository pending provenance/usage review. This does not establish equivalence to the original historical Unsup03.py or bitwise reproduction by executing the current GitHub branch's entry points.

## What changed after the legacy version

The older public `src/` scripts use random stratified splitting, compute entity-level target statistics from the training observations themselves and contain a backward-window count that can incorporate future events. Those outputs **must not be used as validated performance benchmarks**. The later 29-feature script builds timestamp-strict causal histories without using chargeback labels in the feature matrix. It was rerun with the original data and passed synthetic tests for timestamp ties, future-row invariance, and target-label invariance. Remaining concerns include outcome availability time, internal MLP early-stopping scaling, a short historical window, and portability across library versions.

## Reproducibility and responsible publication

- See [`docs/METHODOLOGY_AND_LIMITATIONS.md`](docs/METHODOLOGY_AND_LIMITATIONS.md) for verified claims, open questions and the audit trail.
- The revised [`04_anomaly_detection.py`](experiments/anomaly/04_anomaly_detection.py) stages the historical anomaly model benchmark with **validation-based model selection**. A candidate reconstruction of the original 18-feature preprocessing is now staged at [`03_feature_engineering.py`](experiments/anomaly/03_feature_engineering.py). It independently implements strictly prior temporal counts, and its shared predictors are checked against the 29-feature function using synthetic tests. **This is not the recovered original Unsup03.py**, and it has not yet been compared with the original feature matrices. It was used in an independent private local rerun, but the historical 18-feature metrics remain a separate benchmark. The change does not modify historical scores.
- The documented metric tables are historical, recalculated research results. **No** raw transaction dataset, transaction-level scores, card numbers or original identifiers are committed in this draft.
- The new [`tests/test_research_integrity.py`](tests/test_research_integrity.py) checks causal history behavior and blocks a regression to test-based model selection, without loading private data. See also [`docs/ENVIRONMENT_AND_RUNBOOK.md`](docs/ENVIRONMENT_AND_RUNBOOK.md) for a research reproducibility walkthrough.
- To rerun the **supervised** track locally, keep your authorized `df1.csv` (semicolon-separated) outside version control and execute scripts **01 → 02 → 03** from the repository root. For the anomaly experiment, the staged independent 18-feature reconstruction can produce `processed_data/`, but historical equivalence and full-training reproduction remain unverified. Once both private preprocessing outputs exist, run `python experiments/anomaly/audit_cross_track_alignment.py` for train/validation/test identity, date and label reconciliation.
- Historic anomaly scores are **not calibrated fraud probabilities**. Precision, recall and alert volumes will depend on the deployment base rate and decision policy.

## Business interpretation — without fabricated ROI

The experiments show trade-offs between missed chargebacks and false alerts. A normalized diagnostic cost sensitivity can be explored with `Cost = FP × cost_FP + FN × cost_FN`, but **annual savings, a 72.5% reduction in losses, a R$ 4.95M benefit, a 1,723% ROI and latency below 100 ms are not validated by the available evidence** and should not be advertised as achieved results.

## Repository state

- [`experiments/supervised/`](experiments/supervised/) contains the recovered 29-feature research scripts; [`experiments/anomaly/`](experiments/anomaly/) contains the validation-selection-corrected 18-feature anomaly modeling script.
- The existing [`src/`](src/) directory is **legacy code with documented leakage risks**. It is retained only for history while replacement and automated integration checks are finalized; **do not use it as the validated implementation**.
- Experimental raw data, full prediction tables, saved models and original transaction identifiers are not published. **Redistribution of the underlying payment case data requires independent permission**.
- This draft is **not yet merged**. See the [full audit](docs/PUBLICATION_REVIEW_2026-12.md) and [environment notes](docs/ENVIRONMENT_AND_RUNBOOK.md).

**Contact:** [GitHub](https://github.com/JorgeFumagalli) · [LinkedIn](https://www.linkedin.com/in/jorge-fumagalli/)