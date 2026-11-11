# P07 — KAleep Net

DOI: https://doi.org/10.1109/TNSRE.2025.3606128
Source: `Books\papers\10.1109_tnsre.2025.3606128_96a4.pdf`

Akbar et al. (2025). KAleep-Net: Kolmogorov–Arnold convolutions, BiLSTM, FlashAttention, integrated gradients.
Data/evaluation: EDF20/78 and329 selected SHHS subjects, subject-separated10fold80/10/10 partitions; 30-s five-stage scoring. Filtering .5–40 Hz, artifact rejection and segment normalization. SHHS125 Hz versus generalized100 Hz description needs explicit resampling confirmation.
Method: dual KAN-CNN paths, within-epoch BiLSTM/attention, pooling; temporal feature processing should not be mistaken for across-night stage transition modeling.
Results: TableVI (PDF p9, visually verified) EDF20 accuracy86.5%, F1 76.8%, kappa .79; EDF78 85.0/77.0/.78; SHHS86.4/79.0/.81. Abstract, TableV and TableVI disagree on F1/kappa (TableV SHHS F1 81.0/kappa79.0 versus TableVI79.0/.81). Do not resolve these silently.
Code cited: https://github.com/zobi-logs/KAleep-Net (paper link; not installed or run).
Use: later architecture comparison, not first choice for scarce ear labels.
Limits: GPU training speed is not wearable latency/power evidence; IG importance is not causal validation; reported statistical-testing fold counts also differ. Require source-code reproduction before adopting headline numbers.
