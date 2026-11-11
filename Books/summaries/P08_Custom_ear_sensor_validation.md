# P08 — Custom ear sensor validation

DOI: https://doi.org/10.1111/jsr.14368
Source: `Books\papers\10.1111_jsr.14368_qbqm.pdf`

Borges et al.; online2024, issue2025. Custom ear sensor and sleep-scoring feasibility.
Data:28 participants,14 healthy home recordings and14 clinical patients. Conductive silver fabric/paste on foam earplugs. Compare ear-to-ear ELR and ear-to-contralateral-temporal ET derivations with PSG.
Method: manual and existing automated scoring, not a new end-to-end neural model. ET uses T3/T4 scalp references; it is not fully ear-only. Healthy acquisition256 Hz with .5–70 Hz hardware bandwidth; protocols/scorers differ between groups.
Results (PDF p13 Fig8): clinical automated scoring kappas approximately .74 ELR/.74 ET/.76 PSG. Duration correlations and epoch-level kappa answer different questions. N1 is weaker; patient N1 duration correlation .60 ELR versus .84 ET.
Use: electrode geometry/reference choice and practical acquisition design; relevant to our EARL/EARR/T7/T8 channels, but channel names alone do not establish the same montage.
Limits: small cohort, scoring/protocol heterogeneity; numerical results do not transfer to an unknown amplifier/reference. No supplied custom classifier implementation.
Revisit: pp3–6 sensor/montage/protocol; pp8–14 agreement; p15 discussion. Record reference and ground before computing any new bipolar channel.
