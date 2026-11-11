# P02 — DGC-STGAT

DOI: https://doi.org/10.1016/j.bspc.2026.109687
Source: `Books\papers\10.1016_j.bspc.2026.109687_n8jf.pdf`

Wang et al. (2026). Dynamic multimodal graph coupling for PSG sleep staging.
Data/evaluation: private 50-subject PSG, 5-fold subject-separated training/validation; ISRUC declared external-only test (pp9–10). EEG/EOG/ECG at 200 Hz, 30-s epochs. Reported ISRUC 719,688 epochs for 100 subjects warrants checking against source dataset/version before replication.
Method: modality-specific preprocessing/features; dynamic graph with cosine/Pearson/PLV and cross-modal coupling, graph attention, BiLSTM, modality fusion. Forgetting factor .7; DTW alignment needs scrutiny because warping can alter physiological timing.
Results: accuracy 89.1% private, 88.6% ISRUC. Table15 (p16) macro-F1 .864/.855. Table13 (p15) reports different, not explicitly equivalent F1 values .887/.870; do not substitute those for macro-F1. Approximately 80% median EEG–EOG coupling is a normalized model statistic, not causal physiological contribution.
Use: future multimodal extension only if EOG/ECG are acquired; not a drop-in ear-only baseline.
Limits: private training data; unclear reproducibility details; correlated epochs weaken epoch-level two-proportion significance tests. Attention/coupling visualizations do not establish causality. Current project lacks its modalities.
Revisit: pp3–8 methods; pp9–10 split; pp15–16 ablations/comparison.
