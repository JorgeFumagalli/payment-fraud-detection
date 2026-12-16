# Legacy 25-feature pipeline — not an approved research implementation

> **Historical code only. Do not use `src/` for scientific score reproduction, chargeback decisions, deployment or publication claims.**

This directory predates the reviewed December 2026 research experiments. Its historical approach includes random splitting, target-derived aggregates that can contain the current observation's own `has_cbk`, and potentially noncausal velocity windows. As a result, metrics from this pipeline must **not** be compared with, or substituted for, the reviewed 18- and 29-feature experiments.

The files are intentionally preserved unchanged at this stage for auditability and commit history. They are **not** the default validated path. A future cleanup may move them into an explicitly archived area after import and entry-point dependencies have been examined; moving now without examining imports risks changing behavior without improving scientific validation.

## Reviewed research paths

- [29-feature supervised preprocessing](../experiments/supervised/02_feature_engineering.py) and [modeling](../experiments/supervised/03_supervised_learning.py)
- [18-feature reconstructed candidate preprocessing](../experiments/anomaly/03_feature_engineering.py) and [anomaly models](../experiments/anomaly/04_anomaly_detection.py)
- [Methodological audit](../docs/PUBLICATION_REVIEW_2026-12.md)
- [Reproducibility notes](../docs/ENVIRONMENT_AND_RUNBOOK.md)

The 18-feature candidate has not been proven equal to the original historical `Unsup03.py`, and the anomaly models have not been rerun from it. `has_cbk` indicates recorded chargeback, **not confirmed fraud**. No verified production deployment, latency, realized savings or ROI is asserted.
