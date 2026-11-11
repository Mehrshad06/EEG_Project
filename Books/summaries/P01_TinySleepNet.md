# P01 — TinySleepNet

DOI: https://doi.org/10.1109/EMBC44109.2020.9176741
Source: `Books\10.1109_embc44109.2020.9176741_w7u2.pdf`

Supratak & Guo (2020). Lightweight raw single-channel scalp EEG baseline.
Data/evaluation: Sleep-EDF20/78 and five MASS subsets; subject-separated cross-validation; 30-s, five stages. Wake trimming and epoch counts differ from AttnSleep: not a controlled comparison.
Method: one four-layer CNN branch + unidirectional 128-unit LSTM; about 1.3M parameters versus about 21M DeepSleepNet. Signal shift ±10%, sequence skipping 0–5 epochs, N1 loss weight 1.5; sequence length 15; Adam 1e-4, 200 epochs. No signal filtering in the proposed pipeline.
Results (PDF p4 Table II): EDF20 accuracy 85.4%, macro-F1 80.5%, kappa .80; EDF78 83.1/78.1/.77; MASS-SS3 87.5/83.2/.82. EDF20 N1 F1 only 51.4%.
Use: first compact neural benchmark once subject-labeled sleep data exist. Keep sequence boundaries inside each recording; split subjects before augmentation.
Limits: scalp evidence, no ear-domain validation; smaller network is not measured low-power device performance. Compare on identical subjects/preprocessing, not headline accuracies.
Revisit: pp2–3 architecture, augmentation and training; p4 results.
