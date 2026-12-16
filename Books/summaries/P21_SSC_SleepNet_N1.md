# P21 — SSC-SleepNet / N1-focused pseudo-Siamese learning

DOI: https://doi.org/10.1109/JBHI.2025.3572886
Source: `Books/papers/2025-05-23_improved_N1.pdf`; user-provided accepted-author13page manuscript, not guaranteed corrected final version. Reviewed2026-12-16; architecture/loss/results pages visually checked.

Two single-EEG branches: CNN-LSTM and SE-ResNet. Training uses weightedCE, focal and contrastive losses: (1-lambda)WCE+lambdaFL+CL. Lambda and focal parameters are adaptively adjusted; pair construction and exact adaptive implementation are insufficiently specified for claiming a faithful replication. This is NOT cross-modal teacher/student KD.

Important numerical audit: p10 TableIX macroF1 is84.5/80.4/84.0/76.7% for EDF20/EDF78/SHHS5463/HMC. Abstract instead labels three MGm values89.6/89.5/85.4% as macroF1. Means of per-class F1/confusion calculations support TableIX. N1F1=60.2/58.3/57.8/55.2%. TableVII N1-focused EDF20 reaches67.3% N1F1 but macroF1 drops to~82.0%; not a free overall gain. TableII totals42208 versus42308 in TablesI/IX (100 Wake epochs); text61.0% baseline differs from TableII60.2%.

Use: train-only class weighting, difficult-example and supervised-contrastive ablations, multiobjective N1/global reporting. Our local focal/contrastive adaptation is not their PSN or adaptive loss replication. Their20fold description does not clearly document an inner checkpoint-selection split. Different montage/cropping/cohort prevents direct ranking against our old mixedSC/ST holdout. See mehrshad/research/n1_kd_20261216/docs/paper_numerical_audit.json for reproducible arithmetic.
