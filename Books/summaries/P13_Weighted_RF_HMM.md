# P13 — Weighted RF HMM

DOI: https://doi.org/10.32604/cmes.2020.08731
Source: `Books/additional/P13_Liu_2020_Random_Forest_HMM.pdf`

Liu et al. (2020), CMES123(1):401–426. Missing sheet article downloaded from publisher.
Data: two scalp channels Fpz-Cz/Pz-Oz,100 Hz,30-s five-stage epochs. Original Sleep-EDF epoch-random10fold; expanded selected20-record sets use described leave-one-subject-out. Wake dominates (e.g.37,410/54,587 epochs), unlike wake-trimmed DL benchmarks.
Method: .5–32 Hz fifth-order Butterworth; db6 wavelet packet bands;109 features/channel from30-s epochs and29 overlapping2-s windows; variance selection;100-tree inverse-frequency weighted RF; HMM/Viterbi sequence smoothing.
Results: epoch-random accuracy93.20%,kappa.893 (Table7); selected20SC subject-separated94.34%/.886;10SC+10ST91.97%/.874 with HMM (Table9 p17), versus88.84%/.823 without. N1 F1 .533 on mixed set. Best-subject numbers differ across abstract/body/conclusion; do not cite them as overall performance.
Use: interpretable classical baseline concept, not an implementation to copy unquestioningly.
Limits: p12 emission-estimation wording mentions test subjects; fit HMM/confusion parameters only on training/inner-validation labels. P5 reverses the usual open/closed alpha description; this error must not determine our labels. Table7 counts are inconsistent; overall claims need independent reproduction. WPT frequency bins differ from prose band names (p7 Table2).
Revisit: pp5–13 method/evaluation; pp16–23 results/caveats. Sheet A3 corresponds here.
