# P16 — Individual alpha blocking

DOI: https://doi.org/10.1371/journal.pcbi.1007662
Source: `Books/additional/P16_Hartoyo_2020_alpha_blocking_model.pdf`

Hartoyo et al. (2020), Inferring a simple mechanism for alpha-blocking by fitting a neural population model to EEG spectra.
Data: spectra from 82 subjects with eyes closed/open. The degree of alpha blocking differs considerably across individuals; some show little or no reduction on eye opening.
Method: fit neural-population model to normalized EEG spectra in both states, regularizing inter-condition parameter changes. Jensen–Shannon divergence between normalized spectra summarizes individual spectral change rather than a direct alpha-band power ratio.
Result: among candidate model parameters, changing tonic excitatory input to inhibitory population most parsimoniously explained spectrum changes within the model. This is model-based inference, not direct proof of cellular mechanism.
Use: justify person-specific calibration, continuous confidence and reporting individual response, not one universal alpha threshold.
Limits: spectral-shape metric is not equivalent to raw alpha EC/EO ratio; physiological interpretation depends on model assumptions. No sleep staging or ear-EEG validation.
Revisit: Fig1 individual examples; methods for D_JS and fitting; discussion for model assumptions.
