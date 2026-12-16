# Release gates — chargeback/transaction anomaly research

**Research portfolio release review — 16 December 2026.** Private case data are not redistributed. This document records the evidence and future methodological limitations of the release.

## Evidence already obtained

- The **3,199-row original-format private CSV** was recovered and its local SHA-256 matched the independent aggregate reproduction report. It was **not committed**, and redistribution rights have not been established.
- Chronological splits were rerun locally and matched: **1,908 train / 533 validation / 758 test**, respectively **166 / 87 / 138** chargebacks.
- Independent local 18- and 29-feature reconstructions matched **all 3,199 transaction IDs, dates and labels in order**, and all **18 shared numeric features** matched exactly. These are **cross-track** checks, **not** proof of equivalence with the unavailable historical `Unsup03.py`.
- All **seven models** were rerun locally, and an **aggregate-only report and evidence package** were produced. Historical and new-run values remain distinguished; the historical XGBoost discrepancy was reproduced and not silently replaced.
- Synthetic CI checks cover chronology, same-timestamp exclusion, 1h/24h counts, label invariance, 18/29 cross-track contracts, privacy-safe matrix comparison and validation-only model selection.
- `requirements-research-train.txt` records **observed direct dependencies** for the local CPU run. It is not a complete cross-platform, hash-locked environment or proof that running the GitHub scripts produces identical model outputs.
- The repository's `src/` code is **legacy**, not the approved 18/29-feature model implementation. Its statistical outputs must not be cited as audited benchmark results.

## Exact remaining publication gates

| Gate | Current status | Required final evidence |
|---|---|---|
| 1. Authorized source access | **Local data access done; private source not released** | The user stated that the private case can be used for this portfolio release. No third-party raw-data redistribution rights are asserted. |
| 2. Dataset and cross-track alignment | **Done for private local reconstruction** | Keep source hash and split reconciliation in private records; no row-level data in GitHub. |
| 3. Seven-model empirical rerun | **Done locally; repo-script parity unverified** | Preserve aggregate-only output with reproducible command, configuration, and exact script commit; ideally rerun the repository entrypoints in a clean environment. |
| 4. Original Unsup03 numerical equality | **Not demonstrated; optional for independent reproduction** | If original source/matrices become accessible, compare; otherwise explicitly distinguish reconstructed experiment from historical benchmark. |
| 5. XGBoost variation | **Observed and documented** | Explain selected search parameters, environment variation and AP historical vs rerun; do not claim bytewise reproducibility or retroactively select on test. |
| 6. Legacy repository cleanup | **Partially resolved** | Keep old `src/` and legacy packaging conspicuously separate, or archive safely after verifying references. |
| 7. Publication privacy and license | **Aggregates approved by user; raw input excluded** | User approved the company-neutral code and aggregate-results publication; the dataset's original redistribution license is not independently verified. Never release raw payment records, card tokens, row-level scores or model dumps. |
| 8. Scientific narrative and links | **In review** | Distinguish `has_cbk` from proven fraud, historical vs independently reexecuted metrics, and absence of measured ROI/production deployment. Verify links. |
| 9. End-to-end CI on final head | **Recheck after final changes** | Confirm blocking research-integrity checks green on final head; legacy CI includes nonblocking steps. |
| 10. Final public release | **User requested progression to project publication** | Merge only with green final scientific CI and safe tracked-file audit. No separate LinkedIn publication is included. |

## Privacy and scientific controls

Use Average Precision **on validation** to select models and maximize F2 **on validation** to choose thresholds. Test outcomes are descriptive only. Isolation Forest and the unsupervised AE train without labels; the One-Class AE uses known-normal training labels, so this is **label-informed one-class training**, not fully unsupervised end to end.

The 18-feature candidate is a self-contained reconstruction with strictly earlier event counts, not the original `Unsup03.py`. Models were rerun locally using the reconstructed inputs, not independently proven bitwise equivalent to the original scripts. Original code/data provenance and label maturity at hypothetical scoring time remain limitations.

The publicly staged direct-version file uses Python 3.13.5 and fixed package versions, but full portability requires a clean-install test and additional transitive-environment locking. The old `requirements.txt` and `setup.py` are **legacy** and are not a training lockfile for these experiments.

## Private execution sequence (when authorized)

```bash
# execute ONLY in a local/private checkout with an authorized df1.csv
python experiments/supervised/02_feature_engineering.py
python experiments/anomaly/03_feature_engineering.py --input /secure/df1.csv
python experiments/anomaly/audit_cross_track_alignment.py
python experiments/supervised/03_supervised_learning.py
python experiments/anomaly/04_anomaly_detection.py
python -m pytest -q tests/test_research_integrity.py tests/test_anomaly_preprocessing.py tests/test_anomaly_comparator.py tests/test_cross_track_alignment.py
```

This sequence is a **runbook**, not a guarantee that the latest repo code has been executed end-to-end under a clean pinned environment. Do not put private CSVs or model artifacts into the PR, issues, Actions artifacts or public branches.

## Decision at publication gate

The user requested progressing with the publication of this company-neutral research project. Release may include code, methodology and **aggregate evaluation metrics**, retaining historical/new-run provenance and all limitations. The private case source, individual predictions, card identifiers and fitted models remain excluded. The project's MIT code license does not imply a right to redistribute the underlying input data.
