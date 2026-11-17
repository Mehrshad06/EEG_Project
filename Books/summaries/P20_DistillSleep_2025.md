# P20 — DistillSleep_2025

DOI: https://doi.org/10.1093/sleep/zsaf240
Source: `Books/additional/P20_DistillSleep_2025.pdf`
Reviewed: 2026-11-16. Author results are not our replication.

Park et al.,SLEEP2025. Local PDF is author-submitted30page manuscript, not guaranteed final typeset version; final bibliographic source DOI. Raw200Hz single EEG, multiscale wavelength pooling CNN + hierarchical interepoch Transformer; student uses feature/logit distillation. Six cohorts and external teacher experiments extend beyond EDF. Overlapping sequence probabilities are averaged at inference. Final abstract reports109k-parameter student; do not confuse this with total cost of our frozen encoders/refinement. Useful: frozen representation stages, multiscale views, overlapping context and cost reporting. Our refinement does not implement their teacher/student distillation. Source pp6–11 methods/results, p26 latency table visually checked. Quantization benefits are measured on specific devices; not transferable to our4070. External adaptation uses unlabeled target data and must be separated from strict frozen inference. No external checkpoint is used in our experiments.
