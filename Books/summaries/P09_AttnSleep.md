# P09 — AttnSleep

DOI: https://doi.org/10.1109/TNSRE.2021.3076234
Source: `Books\papers\An_Attention-Based_Deep_Learning_Approach_for_Sleep_Stage_Classification_With_Single-Channel_EEG.pdf`

Eldele et al. (2021). AttnSleep, single-channel scalp EEG,30-s five-stage classification.
Method: multi-resolution CNN (two branches), adaptive feature recalibration with squeeze/excitation, temporal context encoder using multi-head attention and causal convolutions; weighted loss. Primary context is within-epoch features; three-epoch input is an additional experiment.
Data/evaluation: EDF20/78 and329 selected SHHS; subject-wise20fold (LOSO on EDF20). Adam1e-3→1e-4,100 epochs,batch128. Check exact data preparation and selection, not just dataset name.
Results (PDF p7 TableV, visually verified), accuracy/macro-F1/kappa: EDF20 84.4/78.1/.79; EDF78 81.3/75.1/.74; SHHS84.2/75.3/.78. N1 F1 42.6/42.0/33.2, despite higher overall accuracy.
Code: https://github.com/emadeldeen24/AttnSleep (also in supplied sheet; not installed/run). Article is CC BY4.0.
Use: reproducible neural baseline after TinySleepNet/classical features. Compare on exactly the same folds and montage; retrain/adapt for ear data.
Limits: no original ear test; hyperparameter selection described across folds merits separate inner validation in our implementation. Attention is not physiological proof.
Revisit: pp3–5 architecture/loss, pp6–8 protocol/results. Sheet A2 corresponds to this PDF.
