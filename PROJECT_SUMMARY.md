# Payment Fraud Detection — Research Portfolio Summary

> **Status (14 December 2026): historical research case study under technical review. Not production-ready.** The `main` branch still contains an older pipeline that is not an approved implementation. The audited work is staged in pull request #2. The target `has_cbk` is a recorded chargeback, **not verified criminal fraud**.

## What this project actually demonstrates

A comparison of two distinct time-aware tracks on a historical payment dataset:

| Track | Feature set | Models | Verification |
|---|---:|---|---|
| Supervised chargeback classification | 29 attributes | Logistic Regression, Random Forest, XGBoost, PyTorch MLP | All 758 historical test IDs and scores reconciled; full training rerun. Logistic Regression and RF reproduced; MLP differed slightly; XGBoost did not reproduce exactly. |
| Anomaly / one-class detection | 18 attributes | Isolation Forest, unsupervised Autoencoder, label-informed One-Class Autoencoder | Historical test metrics reconciled for the same 758 test transactions. Complete training **not** independently rerun. Original 18-feature preprocessing script **not yet present** in this branch. |

There were 3,199 historical transactions with chronological splits of **1,908 training / 533 validation / 758 test**. Both tracks' test transactions were matched by ID, date and label, but they use different engineered features; their scores are **not an isolated comparison of algorithms**.

## Audited performance: average precision on held-out test

| Model | Test AP | Notes |
|---|---:|---|
| Logistic Regression | **0.7520** | Selected using validation AP; reproduced |
| MLP | 0.7211 historical | Rerun 0.7209 |
| Random Forest | 0.6951 | Reproduced |
| XGBoost | 0.6868 historical | Rerun 0.6748; unresolved version/search difference |
| Isolation Forest | 0.6674 | Test score descriptive, **not** the validation winner |
| One-Class AE | 0.6649 | Anomaly-track model selected by validation AP |
| Unsupervised AE | 0.6188 | Historical test-score reconciliation only |

**The anomaly One-Class AE is label-informed:** it was trained on records labeled `has_cbk=0`. Thresholds and model choice use validation labels; test results must not be used to choose the winner.

## Scientific cautions

- The older `src/` implementation used random splits and features with target leakage / future-event contamination. **It must not be treated as the audited pipeline.**
- A chargeback is only observed after the fact; actual feature and target availability at the operational decision instant have not been independently established.
- The 2019 dataset is short and its prevalence shifts between splits. There is no evidence of prospective generalization, real-time performance or deployment.
- Annual savings, **R$ 4.95 million**, **72.5%** loss reduction, **1,723% ROI**, latency below **100 ms**, and claims of a production API are **unverified legacy assertions**. None should be presented as realized or experimentally established project outcomes.
- Raw payment transactions, identifiers, per-transaction scores and private model artifacts should not be published without disclosure authorization.

## Which code to read

- [Audited supervised experiments](experiments/supervised/) — original scripts and 29-feature preprocessing.
- [Anomaly model script](experiments/anomaly/04_anomaly_detection.py) — corrected validation-based winner selection; depends on a missing original 18-feature preprocessing source.
- [Research methodology and evidence](docs/PUBLICATION_REVIEW_2026-12.md).
- [Reproduction instructions and known limits](docs/ENVIRONMENT_AND_RUNBOOK.md).
- [Causal research-integrity tests](tests/test_research_integrity.py).

## Publication gates still open

1. Run and audit the independent 18-feature reconstruction, verify train/validation/test identity against the 29-feature track and rerun anomaly models; compare with original Unsup03 matrices only if they become available.
2. Preserve and distinguish historical XGBoost metrics from the new run, and pin a training environment.
3. Quarantine/replace the 25-feature legacy `src/` code and its entry points without implying it is fixed.
4. Review the remaining guides and profile text for legacy ROI, deployment and latency claims.
5. Verify input-data/code redistribution permission, and confirm GitHub Actions status.

This file replaces an outdated promotional summary. It is not an approval to merge or deploy.
