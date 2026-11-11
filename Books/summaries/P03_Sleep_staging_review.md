# P03 — Sleep staging review

DOI: https://doi.org/10.1016/j.smrv.2024.101897
Source: `Books\papers\10.1016_j.smrv.2024.101897_apob.pdf`

Yue et al. (2024), Sleep Medicine Reviews 74, 101897. Narrative review of deep-learning automatic sleep staging and clinical translation.
Evidence: literature synthesis, not a new trained model or pooled benchmark. Searches emphasize recent work; quoted model scores retain their original datasets and protocols.
Content: dataset/annotation quality; CNN, RNN and hybrid architectures; multimodal versus reduced-channel monitoring; staging and sleep micro-events; imbalance, explainability, external validation, integration with professional scoring.
Use: project roadmap and evaluation checklist. Record montage, sampling, stage mapping, wake trimming and cohort before comparing methods. Report macro-F1, per-stage recall/F1, kappa and subject-level variation alongside accuracy. Keep a distinct external ear-EEG evaluation.
Limits: review statements about clinical requirements are not universal regulatory thresholds. Reduced-channel research success does not validate diagnosis. Interpretability and usability require direct evaluation.
Revisit: dataset/model tables in early/middle pages; pp8–10 practical translation, research agenda and conclusion. Start here for orientation, then P12/P05/P11 for ear-specific implementation.
