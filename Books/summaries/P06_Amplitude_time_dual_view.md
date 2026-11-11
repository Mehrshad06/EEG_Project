# P06 — Amplitude time dual view

DOI: https://doi.org/10.1109/TNNLS.2022.3210384
Source: `Books\papers\10.1109_tnnls.2022.3210384_6xr8.pdf`

An et al.; online2022, journal volume2024. Amplitude–time dual-view learning from single-channel EEG.
Data: original Sleep-EDF and selected EDFX subjects, Fpz-Cz100 Hz, 30-s epochs. Main experiments use SIX classes (S3 and S4 separate); five-class results are additional.
Method: amplitude difference view plus sparse time view encoding zero crossings/local extrema; parallel CNN branches, hybrid dilated convolutions and attention/fusion.
Results: reported epoch-random10fold accuracies92.21%/92.96%; separate leave-one-subject-out results89.94%/92.07%. Never mix the two evaluation protocols or compare six-class results directly with five-class tables.
Use: optional representation ablation after a basic raw-signal baseline.
Limits: no ear-domain test; small selected cohorts. A stated75/15/15 split sums105%, so exact partition requires clarification. Some physiological wording is unreliable (wake/NREM grouping); do not reuse it as ground truth. CNN frequency-learning limitations are the authors’ motivation, not a general impossibility result.
Revisit: pp4–8 representations/architecture; pp9–13 experimental protocols/results. Check subject identity across all train/validation/test windows.
