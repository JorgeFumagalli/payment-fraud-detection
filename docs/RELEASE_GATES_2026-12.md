## Status update — independent private rerun, 16 December 2026

A newly provided private CSV was available for local reproduction. The local report and aggregate-only result package confirm the expected **3,199 observations**, chronological split **1,908 / 533 / 758**, **391** recorded chargebacks, and identical row identities, timestamps and labels between the 29- and 18-feature reconstructions. All **18 shared numeric features** matched between these independent local reconstructions. This is **NOT** equivalence to the unavailable original Unsup03.py.

All seven models were rerun locally. Supervised Logistic Regression and Random Forest reproduced prior scores; MLP was close when the PyTorch seed was fixed. XGBoost retained an unresolved difference from the historical run. On reconstructed 18-feature inputs, Isolation Forest, U-AE and One-Class AE produced **new** results, with One-Class AE still selected by **validation AP**. The local aggregate evidence is held outside version control pending source disclosure/usage rights review.

Evidence remains private: no raw transaction data, payment-card tokens, original transaction identifiers, row-level test predictions or fitted models are part of this repository update. The source CSV hash and private report must be checked locally. The research training direct-package version manifest is now at [requirements-research-train.txt](../requirements-research-train.txt), and is **not** a full transitive hash lockfile.

**Revised gates:** G1 source access **COMPLETED LOCALLY** but redistribution authorization **OPEN**; G2 population parity **COMPLETED LOCALLY**; G3 seven-model execution **COMPLETED LOCALLY** with aggregate-only records, but repo entrypoint end-to-end reenactment **PENDING**; G4 original Unsup03 equivalence **UNVERIFIED/OPTIONAL**; G5 XGBoost historical mismatch **DOCUMENTED/OPEN**; G6 legacy isolation **PARTIAL**; G7 source license **OPEN**; G8 publication audit and final CI **PENDING**.

A prior public readout of this project's tests (21 tests passing) establishes synthetic integrity only. It is not an independent review of the private source or right to release it.

---

# Publication gates — chargeback research PR #2

**Status:** draft / do not merge to main. **Last review:** 16 December 2026.

## Verified by code or available reports

- The historical supervised pipeline contains **29 feature columns**. Training was previously rerun on 3,199 source records; selected Logistic Regression and Random Forest scores were reproduced in the documented environment. XGBoost remains version/search-sensitive. See [audit](PUBLICATION_REVIEW_2026-12.md).
- The anomaly track historically used **18 features**; its 758 row-level historical test predictions and validation-based selection were reconciled in a prior audit. Those private source files are **not in GitHub**, and the complete historical anomaly training has not been rerun.
- A **self-contained reconstructed 18-feature implementation** now resides in `experiments/anomaly/03_feature_engineering.py`. It implements timestamp-strict historical counts independently of the supervised script. Synthetic tests exercise timestamp ties, window boundaries, future events, missing IDs, label independence, split-only scaling, file export and parity against the supervised history function.
- The anomaly modeling script `04_anomaly_detection.py` validates the 18-feature dimensionality and does not print row-level test predictions. Any generated predictions stay in local ignored paths.
- Private-only check `experiments/anomaly/audit_cross_track_alignment.py` compares **all three partitions** between the independently generated 29- and 18-feature matrices by transaction IDs, order, dates and labels. The comparison is not itself a rerun of training.
- Historical original-vs-reconstructed comparison remains available in `experiments/anomaly/compare_preprocessing.py`, including literal leading-zero identifier preservation.
- The root README and [methodology](METHODOLOGY_AND_LIMITATIONS.md) distinguish the projects' evidence levels. The legacy `src/` code is clearly marked unvalidated.

## Concrete tests and their evidence boundaries

`python -m pytest -q tests/test_research_integrity.py tests/test_anomaly_preprocessing.py tests/test_anomaly_comparator.py tests/test_cross_track_alignment.py`

The *research-integrity* GitHub Actions workflow runs these tests without private data. Successful CI confirms the tested synthetic behavior, **not** historical score replication, provenance or operational deployment. The legacy CI is nonblocking on some checks and must not be used as scientific certification.

## Pending gates before a scientific release

| Gate | Status | Exact acceptance criterion |
|---|---|---|
| G1 — Data access and authorization | **BLOCKED** | An authorized, locally readable copy of the historical source; do not upload it to GitHub, public CI, issues or this PR. |
| G2 — 18/29 population parity | **BLOCKED** | Execute both preprocessors on the same source, then run `audit_cross_track_alignment.py` and obtain 1908/533/758 exact identity/date/label matches. |
| G3 — 18-feature model reexecution | **BLOCKED** | Locally train IF, U-AE and OC-AE using the candidate matrices; preserve validation-selected model/threshold and report **new-run** aggregate metrics separately. |
| G4 — Original Unsup03 equivalence | **OPTIONAL / UNVERIFIED** | If original input matrices become accessible, run `compare_preprocessing.py` and document equality/mismatches. Without them, never claim old model scores were exactly reproduced. |
| G5 — XGBoost discrepancy | **OPEN** | Document environment and search settings, retain historical AP 0.6868 and rerun AP 0.6748 without concealing discrepancies. Exact historical repetition is desirable, not grounds for replacing audited metrics. |
| G6 — Legacy pipeline isolation | **PARTIAL** | `src/` has an explicit warning; consider a future nonbreaking archive after review of setup and imports. Never present this pipeline as the audited entry point. |
| G7 — Data provenance and licensing | **OPEN** | Review dataset origin, license and redistribution permissions; prevent raw transactions/individual predictions from becoming public. |
| G8 — Final CI and documentation | **OPEN UNTIL FINAL COMMIT** | All research-integrity tests pass for final HEAD; README links resolve and claims match results. |

## Local private procedure when authorized source becomes available

From the repository root, in a compatible Python environment:

```bash
python experiments/supervised/02_feature_engineering.py
python experiments/anomaly/03_feature_engineering.py --input /secure/df1.csv
python experiments/anomaly/audit_cross_track_alignment.py
python experiments/anomaly/04_anomaly_detection.py
```

**Note:** the supervised 02 script currently expects `df1.csv` relative to repository root. An authorized local copy or local-only path adaptation is needed; do not commit it. Before starting full training, freeze the local training environment. The anomaly model script writes private outputs under `models/` and `results/`. Do not publish individual test rows, card numbers or identifiers.

Use *historical audited*, *synthetic validation*, *new independently reproduced* and *not verified* as separate evidence categories. Do not relabel old numbers as the output of new code.

## Next explicit user decision

If the historical transaction source cannot be safely accessed, **decide whether to publish a methodology/code-only portfolio case study with historical metrics clearly marked as non-reproduced**, or keep PR #2 unmerged until authorized source access permits the independent empirical rerun.

A new public/synthetic dataset is a separate experiment. Results obtained from it must never be portrayed as reproduction of the 2019 historical figures.
