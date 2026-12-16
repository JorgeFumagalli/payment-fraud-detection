# Reproducibility and research execution — 16 December 2026

This is an **audited historical case study**, not a production fraud detection service. The label `has_cbk` means a recorded chargeback, not an adjudication of fraudulent intent.

## Reproduction status and environment

The original 29-feature supervised pipeline was rerun on 3,199 transaction rows and reproduced its selected Logistic Regression AP (0.7520) and the Random Forest scores exactly. The same 758 test transaction IDs, dates and labels were matched across the supervised and anomaly experiments.

An environment **observed during this rerun**, not a cross-platform lockfile:

| Component | Version |
|---|---|
| Python | 3.13.5 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| XGBoost | 3.1.3 |
| PyTorch | 2.10.0+cpu |
| SHAP | 0.50.0 |

Training and plotting also use Matplotlib, joblib and other transitive dependencies. **The CI requirements file intentionally installs only the small test subset** and is not the complete training environment.

Reexecution differences: MLP historical test AP 0.7211 vs rerun 0.7209 (no classification changes); XGBoost historical AP 0.6868 vs rerun 0.6748 (51 binary decisions changed). The precise cause of the difference in XGBoost's hyperparameter search remains unverified. Do not describe the entire benchmark as bitwise reproducible.

## Supervised run (requires authorized private input)

The root-relative scripts can be run sequentially from the repository root:

```bash
# Place an authorized copy of df1.csv in the local root; never commit it.
python experiments/supervised/01_eda.py
python experiments/supervised/02_feature_engineering.py
python experiments/supervised/03_supervised_learning.py
```

The raw CSV must be semicolon-delimited with columns `transaction_id`, `merchant_id`, `user_id`, `card_number`, `transaction_date`, `transaction_amount`, `device_id`, and `has_cbk`. The scripts write processed matrices and metadata under `artifacts/processed/`, and outputs under `outputs/supervised/`. **These generated records and model artifacts must not be committed without confirming disclosure permission.**

The supervised model-selection measure is **validation Average Precision**. Each classification threshold maximizes **F2 on validation**, not test. Test was held out for evaluation.

## Anomaly track — reconstruction candidate staged; equivalence NOT validated

`experiments/anomaly/04_anomaly_detection.py` is the audited, validation-selection-corrected anomaly model implementation. It consumes the private `processed_data/` exported by the independent reconstructed 18-feature `03_feature_engineering.py`. Isolation Forest and standard U-AE train without target labels; one-class AE uses labeled normal training cases. The latter is **label-informed**, not strictly unsupervised.

A separate candidate preprocessor now exists at `experiments/anomaly/03_feature_engineering.py`. It independently reconstructs 18 features with strictly earlier timestamps (the shared causal counts are cross-checked against the supervised algorithm using synthetic cases) and writes local `processed_data/` compatible with the anomaly modeling script. **It is not the original Unsup03.py; its matrix values and ordering have not yet been compared with the historical artifacts. Do not describe the historical 18-feature scores as reproduced by the candidate.** The historical predictions were previously reconciled, and a **new independent local rerun of all three anomaly models was completed on 16 December 2026** with reconstructed inputs; historical and new-run results are explicitly separated in the root README. To produce local candidate matrices, use `python experiments/anomaly/03_feature_engineering.py --input /secure/df1.csv`; then, from the repository root, run `python experiments/anomaly/04_anomaly_detection.py` only if you have permission to use the private dataset. Do not commit generated outputs. The CI exercises data-free synthetic checks and does not itself independently rerun the training experiment.

## Synthetic checks

```bash
python -m pip install -r requirements-research-ci.txt
python -m pytest -q tests/test_research_integrity.py tests/test_anomaly_preprocessing.py tests/test_anomaly_comparator.py tests/test_cross_track_alignment.py tests/test_publication_safety.py
```

The tests cover strict prior timestamp history, simultaneous transactions, 1-hour and 24-hour recurrence windows, future-event invariance, target-label invariance, the 29-feature schema, and validation-based model selection. These tests are **blocking in the separate research-integrity workflow**, unlike the nonblocking checks in the legacy CI.

## Remaining research limitations

1. A fully transitive hash-locked clean-environment rerun has not been shown; the direct-version manifest is `requirements-research-train.txt`.
2. Historical `Unsup03.py` feature-matrix equivalence remains unverified, even though the independent 18-feature reconstruction was rerun locally.
3. The XGBoost hyperparameter-search difference remains documented, not explained.
4. Legacy 25-feature `src/` and its packaging remain present but are explicitly **not the approved research implementation**.
5. We do not know historical operational label maturity or prospective generalization. No production or ROI claims are made.
6. Data from the private case, per-row model outputs and fitted models must not be redistributed through this repository.

## Cross-track population gate (private local check)

After independently running the supervised and 18-feature preprocessors locally on the *same authorized raw input*, run:

```bash
python experiments/anomaly/audit_cross_track_alignment.py
```

The tool verifies that **all three train/validation/test partitions** contain identical transaction IDs (including order), dates and labels, with 29 and 18 model columns respectively. On historical input, the expected row counts are 1,908 / 533 / 758. This is stronger than checking only the 758 test rows, but it **does not prove equivalence of the two feature matrices or of the original Unsup03.py**. The command must not output or publish row-level data.

## Historical 18-feature equivalence gate (private local check)

The reconstructed candidate can be compared to an authorized copy of **original Unsup03.py output** without posting transaction records to GitHub:

```bash
python experiments/anomaly/03_feature_engineering.py --input /secure/df1.csv --output /secure/processed_18_candidate
python experiments/anomaly/compare_preprocessing.py --historical /secure/processed_18_original --candidate /secure/processed_18_candidate
```

The comparator requires `X_train/validation/test.csv`, `y_train/validation/test.csv`, `meta_train/validation/test.csv` and `feature_columns.json` in **both** directories, checks exact row/column schema and order, compares feature values within explicit numerical tolerances, labels and metadata, and exits nonzero on differences. It reports only aggregate counts/deltas, no IDs or transactions. A successful comparison establishes equality only for the supplied files, not authentic provenance, retrained models, or permission to publish the underlying data. Original Unsup03.py might differ from the candidate; **do not silently substitute new scores for historical scores**.

Legacy `src/` is separately flagged in [src/README.md](../src/README.md). The legacy CI is labeled historical and may have nonblocking checks; the separately named research-integrity workflow is the scientific gate.
