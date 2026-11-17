# P19 — Physiology_confidence_2026

DOI: https://doi.org/10.3389/frsip.2026.1956948
Source: `Books/additional/P19_Physiology_confidence_2026.html`
Reviewed: 2026-11-16. Author results are not our replication.

Shih et al.,21Oct2026. EDF20,39 nights; fixed14/3/3subject train/val/test. LogSTFT spectral gates, depthwise CNN/ECA and2layer4head Transformer centered7epochs;90s future context. Raw accuracy=.8469, macroF1=.7905; Viterbi macroF1=.7777 (Table3). Three seeds characterize optimization, not independent people. Removing neighboring supervision performs best in their retraining ablations. Useful: adaptive representation gates, separate raw/postprocessed tables, confidence/calibration and transition-boundary evaluation. Limitations: only3 testpeople; epoch bootstrap ignores subjectdependence; overlapping alpha8–13/sigma12–16 masks do not isolate biological contributions;80% coverage accuracy must not be ranked against100% coverage. Our study uses a different cohort, frozen raw/spectral embeddings and per-subject descriptive intervals. HTML fulltext archived; sections2–4 reviewed, no local PDF claimed.
