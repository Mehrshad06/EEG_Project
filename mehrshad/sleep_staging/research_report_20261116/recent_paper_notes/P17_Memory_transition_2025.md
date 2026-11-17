# P17 — Memory_transition_2025

DOI: https://doi.org/10.3390/brainsci15080789
Source: `Books/additional/P17_Memory_transition_2025.xml`
Reviewed: 2026-11-16. Author results are not our replication.

MASS SS3/SS5; derived frontal Fp1-Fp2; native30s/20s, LOSO.37 time/spectral/wavelet features feed128/64/32 FNN. A second FNN receives previous predicted probabilities propagated through a transition matrix. Confidence fallback/rejection combines models. Claimed maximum85.4% accuracy/.79kappa is not full-coverage Sleep-EDF performance. Sections3.3–3.5: db4 wavelets, Higuchi complexity, softmax memory; section4 and6: N1 ambiguity and rejected epochs. Useful: train-only transition prior, feature ablation, coverage-aware reporting. Cautions: dataset-level transition wording and per-subject normalization need auditing before reuse; train one-hot prior vs inference predicted prior creates exposure mismatch; rejection improves retained-epoch accuracy partly by excluding difficult epochs. We implement a different hybrid NN-HMM and retain100% primary coverage.
