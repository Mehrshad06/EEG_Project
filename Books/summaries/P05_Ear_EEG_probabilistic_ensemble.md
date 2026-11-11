# P05 — Ear EEG probabilistic ensemble

DOI: https://doi.org/10.1109/JBHI.2025.3599874
Source: `Books\papers\10.1109_jbhi.2025.3599874_fy9a.pdf`

Liang et al. (2025). Probabilistic classifier ensemble for automatic ear-EEG sleep staging.
Data/evaluation: 20-subject ear-PSG, separate 20-subject multi-night ear-feature data, and EDF20; leave-one-subject-out. Cross-ear derivation; raw ear data downsampled500→100 Hz; 30-s epochs, five stages.
Method: 110 engineered features (time, CWT, spectral, nonlinear and physiological proxies), XGBoost+LDA posterior combination, confusion-based weights and optional transition correction. Context1/3/7 epochs; seven-epoch arrangement uses four past and two future epochs, so at least60 s future context.
Results (p8 TableIV): seven-epoch XLW accuracy/kappa ear-PSG81.4%/.749, earFeature84.1%/.779, EDF84.3%/.782. Transition assistance is more useful with short context and can cease helping with long context.
Use: highly relevant classical ear baseline; compare features+RF or XGB, then calibrated ensemble and training-only temporal smoothing.
Limits: healthy small cohorts; published datasets/montages differ from ours. Learn confusion-derived weights/calibration/transition parameters on training or inner-validation subjects only. The article description needs careful replication to exclude held-out-label use; this is a concern, not proof of leakage. EEG-derived EOG/EMG proxies are not separately measured modalities.
Revisit: pp3–6 features/ensemble/split, pp7–10 results and context.
