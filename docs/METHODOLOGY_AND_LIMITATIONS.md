# Methodology, reproducibility and limitations — chargeback research

> **Status:** audited historical case study and reconstructed experimental pipeline. Not a deployed fraud prevention system. The recorded label `has_cbk` denotes a chargeback, **not proven fraudulent intent**.

## Scope and source availability

The historical dataset comprised **3,199 payment transactions** observed over a short period in November–December 2019. The original source is not distributed in this repository. Access/redistribution rights must be confirmed independently before sharing any raw transactions, identifiers, saved model artifacts or individual scores.

The historical chronological partitions are **1,908 training / 533 validation / 758 test** transactions. Both supervised and anomaly historical prediction reports match the *same 758 test IDs*, according to the prior audit; the underlying records are not committed.

## Research paths: do not conflate

| Track | Number of predictors | How it was verified | What is pending |
|---|---:|---|---|
| Supervised | 29 | Recovered original scripts and training rerun. LR and RF reproduced; MLP close; XGBoost environment-sensitive. | Pin full environment, investigate XGBoost run variation. |
| Anomaly + one-class | 18 | Historical test prediction scores/labels reconciled; original Unsup03.py reviewed in a prior static audit. | Independently reconstructed and trained locally in December 2026; exact historical Unsup03 numerical equivalence and clean cross-platform rerun remain unverified. |

For an explicit, auditable alternative to the unavailable original, `experiments/anomaly/03_feature_engineering.py` now independently reconstructs the 18-feature schema using strictly earlier timestamps. It is **not** a recovered copy of `Unsup03.py`, and **no numerical equivalence to the 2019 historical feature matrices or scores has been established**. This distinction must remain in the README even if synthetic tests pass.

The 18-feature candidate uses log transaction amount, missing-device indicator, sine/cosine of hour and weekday, plus 12 log-transformed counts (total, last 1h, last 24h) for user, card, device and merchant. Counts exclude equal-timestamp and future events. Missing entity IDs receive no invented shared history. All predictors are calculated before splitting; the `StandardScaler` is fitted to train only. Splits are date-based at 2019-11-25 and 2019-11-29.

**Important:** even mathematically time-aware engineering does not establish when all raw attributes would actually have become available in a live scoring system. In particular, labels may mature substantially after the payment event.

## Model selection, outcomes and evaluation

- Primary model selection: **Average Precision (AP) on validation**. Threshold selection: **F2 on validation**. Final test used only for descriptive held-out evaluation.
- Isolation Forest and U-AE fit unlabeled training observations; OC-AE uses only training observations labeled `has_cbk=0`. The latter is *label-informed one-class learning*. All three thresholds use validation labels.
- Historical supervised selected Logistic Regression: test AP **0.7520** and ROC-AUC **0.8935**. The exact score was rerun successfully.
- Historical anomaly selected One-Class AE using validation AP **0.6294**; its historical test AP **0.6649**. Isolation Forest observed test AP **0.6674** does not justify choosing it retroactively.
- Historical XGBoost AP **0.6868** versus audited rerun **0.6748**. Cause unconfirmed; do not overwrite one set with the other.
- Tests with constructed synthetic transaction data check chronology, simultaneous timestamps, future-event invariance, label invariance, numerical parity of shared features and train-only scaling. **They are correctness tests, not empirical replication.**
- No prospective evaluation, calibration for today's base rate, operational cost estimate, statistical proof of superiority or causal interpretation is established.

## Legacy implementation and unsupported claims

The older 25-feature `src/` implementation is retained solely for historical reference. Its random splitting, target-derived aggregates and future-event contamination can inflate apparent performance. See [legacy warning](../src/README.md). Do not use its model metrics in this experiment.

The repo does **not** demonstrate realized savings of R$ 4.95 million, 72.5% loss reduction, 1,723% ROI, production inference under 100 milliseconds, or a working deployed fraud-control system. Legacy documents that still mention these numbers are prominently marked historical and unverified.

## Reproducibility and release status

- On 16 December 2026 all seven models were reexecuted locally on the private case dataset. The two pipelines' population, split identities and 18 shared numeric predictors were checked; aggregate metrics are separately labeled historical and new-run in the root README.
- The original Unsup03 matrices were not available. Consequently the reconstructed anomaly results should **not** be described as exact reproductions of historical model scores.
- The private transaction-level inputs, fitted weights and row-level predictions are not distributed. Publishing aggregated retrospective evidence does not authorize redistribution of the private dataset.
- Synthetic tests are blocking on GitHub Actions; a clean hash-locked environment, provenance of historical Unsup03 output, temporal label availability and XGBoost run-to-run differences remain open research limitations.

See [execution guide](ENVIRONMENT_AND_RUNBOOK.md), [December audit](PUBLICATION_REVIEW_2026-12.md), and [the research PR](https://github.com/JorgeFumagalli/payment-fraud-detection/pull/2).
