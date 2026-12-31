"""Supplementary decision rule; the standard argmax results stay unchanged."""
import numpy as np
from sklearn.metrics import f1_score
from subject_evaluation import metrics, validate

GRID = np.exp(np.linspace(np.log(.25), np.log(4.), 81))


def shifted_logits(logits, temperature, multiplier):
    z = np.asarray(logits, dtype=float) / temperature
    z = z.copy()
    z[:, 1] += np.log(multiplier)
    return z


def select_multiplier(validation, temperature):
    """Maximize equal-person validation Macro-F1 under a precision constraint."""
    validate(validation)
    y = validation['truth']; subjects = validation['subjects']
    baseline = metrics(y, validation['logits']/temperature)
    # Never intentionally trade away baseline validation N1 precision.
    floor = max(.20, baseline['N1_Precision'])
    choices = []
    for value in GRID:
        z = shifted_logits(validation['logits'], temperature, value)
        m = metrics(y, z)
        if m['N1_Precision'] + 1e-12 < floor:
            continue
        scores = [f1_score(y[subjects == s], z[subjects == s].argmax(1),
                          labels=range(5), average='macro', zero_division=0)
                  for s in sorted(set(subjects))]
        choices.append((float(np.mean(scores)), -abs(float(np.log(value))), float(value), m))
    if choices:
        score, _, multiplier, m = max(choices, key=lambda x: (x[0], x[1]))
        fallback = False
    else:
        multiplier = 1.; m = baseline; fallback = True
        z = validation['logits']/temperature
        score = float(np.mean([f1_score(y[subjects == s], z[subjects == s].argmax(1),
                                       labels=range(5), average='macro', zero_division=0)
                               for s in sorted(set(subjects))]))
    return dict(multiplier=multiplier, T=float(temperature),
                precision_floor=floor, validation_precision=m['N1_Precision'],
                baseline_validation_precision=baseline['N1_Precision'],
                validation_subject_macro_f1=score, fallback_unchanged_argmax=fallback,
                fit_subjects=sorted(set(subjects.tolist())), fit_scope='validation_only',
                grid='81 log-spaced N1 odds multipliers, .25..4; closest-to-1 tie break',
                objective='equal-person Macro-F1; precision >= max(.20, baseline precision)')
