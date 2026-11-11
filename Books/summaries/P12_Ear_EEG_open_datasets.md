# P12 — Ear EEG open datasets

DOI: https://doi.org/10.1038/s41597-025-04579-8
Source: `Books/additional/P12_Mikkelsen_2025_fulltext.xml`

Mikkelsen et al. (2025), Scientific Data12:301. Added because it directly supplies ear-EEG sleep data and calibration recordings.
Data:320 nights from30 healthy adults: EESM19,20 subjects with4 PSG nights each plus10 subjects×12 ear-only nights; EESM23,10 subjects×2 PSG nights plus10×10 ear-only nights. Thus100 PSG-scored nights and220 ear-only nights, not320 labeled nights. EESM19 PSG scored twice.
Montages: dry custom/generic earpieces; released signals average-referenced. Calibration includes eyes-open/closed, jaw and eye movements. BIDS EEGLAB .set, manual event .tsv, metadata .json. Use released BIDS, since hardware peculiarities require correction.
Access: https://openneuro.org/datasets/ds005185 and https://openneuro.org/datasets/ds005178 . Python processing supplied under code. SeqSleepNet transfer validation; authors report lower EESM23 performance than prior work, possibly preprocessing translation.
Use: highest-priority dataset for our missing sleep labels. Split by person across all nights, fit preprocessing on training subjects, retain unscored exclusions.
Limits: healthy young cohort, montage/domain shift; sleep preprocessing not automatically suitable for calibration. Full article XML archived from Europe PMC because publisher PDF returned a challenge page. No EEG dataset downloaded.
