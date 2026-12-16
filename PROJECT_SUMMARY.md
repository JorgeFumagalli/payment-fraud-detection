# Payment Fraud Detection — Research Portfolio Summary

> **Status (16 December 2026): aggregate retrospective research portfolio release. Not production-ready.** The target `has_cbk` is a recorded chargeback, **not verified criminal fraud**. The older `src/` pipeline is retained solely as unvalidated legacy code. The dataset originated from a private case study; the organization is not named.

## What this project actually demonstrates

A comparison of two distinct time-aware tracks on a historical payment dataset:

| Track | Feature set | Models | Verification |
|---|---:|---|---|
| Supervised chargeback classification | 29 attributes | Logistic Regression, Random Forest, XGBoost, PyTorch MLP | All 758 historical test IDs and scores reconciled; full training rerun. Logistic Regression and RF reproduced; MLP differed slightly; XGBoost did not reproduce exactly. |
| Anomaly / one-class detection | 18 attributes | Isolation Forest, unsupervised Autoencoder, label-informed One-Class Autoencoder | Historical test metrics reconciled. All three anomaly models independently rerun locally with the new reconstructed 18-feature pipeline; exact equivalence to historical Unsup03 remains unverified. |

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
- [Anomaly model script](experiments/anomaly/04_anomaly_detection.py) — corrected validation-based winner selection; consumes output from the reconstructed 18-feature preprocessing script.
- [Research methodology and evidence](docs/PUBLICATION_REVIEW_2026-12.md).
- [Reproduction instructions and known limits](docs/ENVIRONMENT_AND_RUNBOOK.md).
- [Causal research-integrity tests](tests/test_research_integrity.py).

## Remaining research limitations

- The 18-feature anomaly rerun is independently reconstructed; **historical Unsup03 numerical equivalence is not established**.
- XGBoost differs between historical and new environments; full cross-platform locking is future work.
- Source transaction data and transaction-level predictions are private and **not distributed**.
- The 25-feature legacy `src/` implementation is not the approved research entry point.
- The code and aggregate metrics do not demonstrate production fraud detection, realized savings or ROI.

See the [release methodology and aggregate comparison](README.md) and [release gates](docs/RELEASE_GATES_2026-12.md).
