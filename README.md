# Chargeback Risk Ranking — Time-Aware Machine Learning and Anomaly Detection

**Research portfolio | Python · scikit-learn · XGBoost · PyTorch · temporal evaluation · anomaly detection**

This project studies **recorded payment chargebacks** (`has_cbk`) using transaction-history predictors. A chargeback label is **not proof of criminal fraud**. The dataset originated from a **private case study**; the organization is intentionally not identified. The repository distributes research code, methodology and aggregate metrics only, **not** the transaction database or row-level predictions.

## Research question

How well can past transaction behavior rank transactions that subsequently receive a chargeback label, with strict chronological validation and explicit controls against target and temporal leakage?

## Data and methodology

- **3,199 historical transactions** during November–December 2019; **391 chargebacks**.
- Strict temporal split: **train 1,908 (166 chargebacks)**, **validation 533 (87)**, **test 758 (138)**.
- **29 supervised features** versus **18 anomaly/one-class features**; the two tracks use the same transaction IDs, dates, labels and split order. A private local comparison confirmed 18 matching shared numeric predictors.
- Strictly prior behavioral history for user, card, device and merchant; no future or same-timestamp transactions included in historical counts.
- **Average Precision (AP) on validation** determines the selected model **within each track**; F2 on validation chooses the model's decision threshold. Test metrics are reported after those choices.
- **Isolation Forest** and the standard **Unsupervised Autoencoder** are fitted without labels. The **One-Class Autoencoder** fits only on training records labeled `has_cbk=0`, and is therefore *label-informed one-class learning*, not fully unsupervised.

## Independent local rerun — 16 December 2026

The following are aggregate scores from the private local rerun. The anomaly pipeline uses an **independent reconstruction** of the historical 18-feature preparation and is **not proven numerically equivalent to the original historical `Unsup03.py`**. The results are distinguished from the older benchmark below.

| Track | Model | Validation AP | Test AP | Test ROC-AUC | Test F2 |
|---|---|---:|---:|---:|---:|
| Supervised · 29 features | **Logistic Regression — selected** | **0.6683** | **0.7520** | **0.8935** | 0.7317 |
| Supervised · 29 features | MLP | 0.6597 | 0.7209 | 0.8882 | 0.7368 |
| Supervised · 29 features | Random Forest | 0.6258 | 0.6951 | 0.8907 | 0.7412 |
| Supervised · 29 features | XGBoost | 0.6175 | 0.6748 | 0.8757 | 0.7176 |
| Anomaly · 18 features | **One-Class AE — selected** | **0.6520** | **0.6805** | **0.8865** | **0.7415** |
| Anomaly · 18 features | Isolation Forest | 0.6063 | 0.6694 | 0.8830 | 0.7410 |
| Anomaly · 18 features | Unsupervised AE | 0.6210 | 0.6233 | 0.8640 | 0.7045 |

**Selection matters:** the highest test AP is not an acceptable reason to change a choice originally made on validation. Test set comparisons between 18 and 29 features are descriptive **same-population** comparisons, not controlled experiments that isolate the algorithms.

## Historical benchmark versus independent rerun

| Model | Historical test AP | Rerun test AP |
|---|---:|---:|
| Logistic Regression | 0.7520 | 0.7520 |
| Random Forest | 0.6951 | 0.6951 |
| MLP | 0.7211 | 0.7209 |
| XGBoost | 0.6868 | 0.6748 |
| One-Class AE | 0.6649 | 0.6805 |
| Isolation Forest | 0.6674 | 0.6694 |
| Unsupervised AE | 0.6188 | 0.6233 |

Logistic Regression and Random Forest reproduced the earlier AP results; the MLP difference was small. XGBoost selected different hyperparameters in the newer environment and yielded a lower test AP; its root cause is **not established**. Differences in the anomaly track reflect an independently reconstructed feature pipeline and a new training run; no exact equivalence to the original preprocessing or weights is claimed.

The table of previously audited historical evaluation metrics remains available in [results/audited_model_comparison.csv](results/audited_model_comparison.csv). It is **historical evidence**, not a replacement for the rerun.

## Research implementation

| Location | Purpose |
|---|---|
| [experiments/supervised/](experiments/supervised/) | 29-feature EDA, preprocessing and supervised modeling |
| [experiments/anomaly/03_feature_engineering.py](experiments/anomaly/03_feature_engineering.py) | Self-contained reconstructed causal 18-feature preprocessing |
| [experiments/anomaly/04_anomaly_detection.py](experiments/anomaly/04_anomaly_detection.py) | Isolation Forest, U-AE and One-Class AE with validation-based model selection |
| [experiments/anomaly/audit_cross_track_alignment.py](experiments/anomaly/audit_cross_track_alignment.py) | Private-only verification of population and split identity |
| [tests/](tests/) | Synthetic leakage, temporal-integrity, safety and public-link checks |
| [docs/METHODOLOGY_AND_LIMITATIONS.md](docs/METHODOLOGY_AND_LIMITATIONS.md) | Research design and limitations |
| [docs/ENVIRONMENT_AND_RUNBOOK.md](docs/ENVIRONMENT_AND_RUNBOOK.md) | Local execution and reproducibility instructions |
| [docs/RELEASE_GATES_2026-12.md](docs/RELEASE_GATES_2026-12.md) | Evidence gates and remaining limitations |

The research software versions observed in the local CPU run are recorded in [requirements-research-train.txt](requirements-research-train.txt). That file is an **exact direct-dependency version manifest**, not a cross-platform hash-locked environment.

**Privacy:** run using a locally authorized `df1.csv` and keep the raw source, card identifiers, row-level predictions, fitted models and processed matrices outside public version control. This repository does not provide the private source database.

## What is and is not reproducible

The historical supervised experiments were rerun and two models' aggregate AP scores matched exactly; the local study also reran the three anomaly methods on independently reconstructed 18-feature inputs, with two equal-seed runs producing identical aggregate results. GitHub Actions tests protect the stated *synthetic* integrity and public-file safety properties. **A completely clean, hash-locked, cross-platform checkout-to-training run has not been demonstrated.** The original historical 18-feature source and matrices were not recovered, so bitwise equivalence is unverified.

The older [src/](src/) pipeline (25 features) is retained for audit/history only. It contains documented **target/temporal leakage risks** and is **not** the approved implementation; the legacy CLI, training instructions and historical packaging are not a production-ready system.

## Limitations and responsible interpretation

- The evaluation covers a short historical period with rising chargeback prevalence: **8.70% / 16.32% / 18.21%** in train / validation / test. Results should not be projected to new periods, merchants or jurisdictions.
- The timing at which outcome labels became available in actual operations has not been established; retrospective target labels must not be used as predictors at scoring time.
- AP/precision/recall depend on prevalence, review policy and threshold; neither track establishes calibrated live risk probabilities.
- The 18- and 29-feature tracks cannot be interpreted as an algorithm-only causal comparison.
- **No production deployment, verified latency, realized annual savings, avoided fraud amount, loss reduction or ROI is demonstrated.** Earlier legacy promotional claims are withdrawn.
- The code is MIT-licensed, but that license does not grant permission to redistribute third-party transaction data, individual predictions or models trained on private records.

## Project status and contact

**Research portfolio release:** code, auditable methodology and aggregate retrospective results. Not a payment authorization service and not an operational fraud-prevention tool.

[GitHub profile](https://github.com/JorgeFumagalli) · [LinkedIn](https://www.linkedin.com/in/jorge-fumagalli/)
