# P10 — NextSense in ear validation

DOI: https://doi.org/10.1186/s42234-026-00207-x
Source: `Books\papers\s42234-026-00207-x.pdf`

Berent et al. (2026), Bioelectronic Medicine12:13. In-ear versus scalp scoring and daytime wakefulness testing.
Design:24 subjects (16 healthy,8 central hypersomnolence),16 restricted overnight sessions and126 MWT trials; three manual scorers and consensus. This is device/scorer agreement, not trained-model classification accuracy. Overnight evaluation is healthy-only; laboratory supervision, not demonstrated home performance.
Signals: dry ear electrodes, cross-head and ipsilateral derivations;200 Hz acquisition, bandpass .3–40, device-specific19–21/39–41 filtering. Do not copy those notches to our unknown device.
Results: Table2 p9 overnight kappa .768, MWT .502. Reported F1 .856/.952 has unclear averaging and wake imbalance; do not call macro-F1. Overall MWT SOL ICC .55 (126 trials); subject-averageICC .71. Conditional both-detect subset37 trials ICC .82; NOT all-trial performance. Overall sleep detection sensitivity .627/specificity .896; patient sensitivity .545. N1 sensitivity near54% is a key limitation.
Use: realistic requirements for N1, montage and validation; separate sleep-onset detection from five-stage scoring.
Limits: small cohorts, modality-visible scorers, consensus self-inclusion and restricted-night protocol. PDF contains broken inline-equation placeholders; use legible tables rather than guessing missing values.
Revisit: pp3–8 methods; pp9–14 tables; pp18–23 limitations and conditional analyses.
