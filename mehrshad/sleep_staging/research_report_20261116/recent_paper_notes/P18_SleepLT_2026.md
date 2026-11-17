# P18 — SleepLT_2026

DOI: https://doi.org/10.3390/app16094092
Source: `Books/additional/P18_SleepLT_2026.pdf`
Reviewed: 2026-11-16. Author results are not our replication.

Yang et al.,2026. Single Fpz-Cz SleepEDF78 and329 SHHS recordings;100Hz/30s; subject5fold with inner subjectvalidation (~70/10/20). Epoch encoder combines multikernel convolution and learnable Haar-wavelet processing. Encoder is frozen before long-sequence latent Fourier attention. Table2 p10: EDF78 sequence1/20/100/200 macroF1=.781/.814/.828/.838; last accuracy=.884, N1F1=.522. These are author claims under their protocol; not our mixedSC/ST split. SHHS peaks at100 epochs; more context is not universally better. Useful: frozen encoder caching, longer bounded context, multiview/wavelet ablation. Our GRU20/Transformer40 refinement is independently designed, not SleepLT reproduction. Check pp4–9 methods,pp10–14 results. Main table visually checked. Caveat: many EDF comparator numbers come from different publications, not common reruns.
