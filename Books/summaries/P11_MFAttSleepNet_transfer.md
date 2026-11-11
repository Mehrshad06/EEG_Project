# P11 — MFAttSleepNet transfer

DOI: https://doi.org/10.1109/ACCESS.2026.3656963
Source: `Books\papers\Single-Channel_Ear-EEG_Automatic_Sleep_Staging_With_a_Deep_Transfer_Learning_Approach.pdf`

Liu et al. (2026). MFAttSleepNet, single-channel ear-EEG transfer learning.
Data: SHHS scalp pretraining→EDF20 and20-subject in-house bilateral T1–T2 ear EEG.100 Hz,30-s epochs,five stages,subject-wise10fold; sequences30epochs (15min), so latency/online assumptions matter.
Method: three-resolution CNN feature extractor + attention-based sequence representation. Fine-tune CNNs+softmax, freeze attention in preferred transfer; shift/noise augmentation and class weighting. Keep augmentation within training subjects only.
Results (PDF p12 Table6 visually verified): ear raw/no-transfer73.6±4.0%, macro-F1 65.7±3.9; raw/transfer76.3±3.9. Augmented/no-transfer83.8±12.0%, MF81.1±14.2,kappa.773; augmented/transfer84.3±10.6%, MF80.5±13.4,kappa.775. Thus transfer's augmented gain is only0.5 percentage point and macro-F1 decreases; augmentation drives most accuracy gain. EDF86.6%,MF80.7,kappa.810.
Use: most direct deep transfer candidate after an ear-specific baseline.
Limits: small private ear dataset; code on request, data release intention is not present availability. Discussion reports84.0/.777 instead of Table6; preserve discrepancy. Source misdescription of EDF cohorts needs checking. Large variation prevents treating84.3% as guaranteed device performance.
Revisit: pp4–8 model/data; pp9–12 transfer/augmentation; p13 availability.
