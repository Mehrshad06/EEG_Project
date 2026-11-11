# P04 — Hybrid dataset distillation

DOI: https://doi.org/10.1088/1741-2552/ae1f3c
Source: `Books\papers\10.1088_1741-2552_ae1f3c_fty8.pdf`

Guo et al. (2025), J Neural Engineering 22, 066013. Hybrid sleep dataset distillation.
Data/evaluation: Sleep-EDF20/78 and selected low-AHI SHHS; subject-separated 10-fold evaluations. Distill only the training partition. Test synthetic data across six downstream architectures and random initializations.
Method: gradient matching followed by distribution matching using MMD/HSIC; combine random and contiguous minibatches for temporal information. 10/50/100 synthetic epochs per class; 100/class means 500 total.
Results (PDF p14 Table7): SeqSleepNet at 100/class accuracy 82.2 vs full-data 84.6 on EDF20; 79.4 vs82.6 EDF78; 82.7 vs85.6 SHHS. Distillation itself takes substantial computation (Table9, roughly76–114 minutes), although downstream training is faster.
Use: later experiment for storage/training efficiency after establishing a reliable baseline. Keep synthesis and hyperparameter selection inside training folds.
Limits: no ear validation; synthetic data are not a privacy guarantee without a formal mechanism. Check inconsistencies between default and sensitivity-optimal mixing weights and dataset class counts/percentages. Not the right first project step.
Revisit: pp3–8 objective and minibatches; pp9–17 experiments; p18 availability (third-party data restrictions, authors on request).
