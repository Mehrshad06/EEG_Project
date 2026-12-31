"""Independently recompute published V2 rows and paired bootstrap from saved logits."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

W = Path(__file__).resolve().parent
REPORTS = W/'reports'
RUNS = W/'runs/eesm23_loso_robust'
MODELS = ['teacher', 'student_ce', 'kd_raw', 'kd_control', 'kd_alpha_direct', 'kd_full_dynamic']


def csv_rows(name):
    with (REPORTS/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    published = csv_rows('eesm23_loso_robust_per_subject.csv')
    calibration = csv_rows('eesm23_loso_robust_calibration.csv')
    assert len(published) == 300
    checks = 0
    for fold in range(10):
        for model in MODELS:
            buckets = {}
            for seed in [433, 434, 435] if model in MODELS[3:] else [0]:
                path = RUNS/f'fold{fold:02d}'
                path = path/model if model in MODELS[:2] else path/'refinements'/model/f'seed{seed}'
                with np.load(path/'test_predictions.npz', allow_pickle=False) as z:
                    y = z['truth']; logits = z['logits']
                artifact = next(r for r in calibration if int(r['fold']) == fold and r['model'] == model and int(r['seed']) == seed)
                assert f'sub-{fold+1:03d}' not in artifact['fit_subjects'].split(',')
                for state in ['raw', 'temperature']:
                    scaled = logits/float(artifact['T']) if state == 'temperature' else logits
                    p = softmax(scaled.astype(float), axis=1)
                    rules = [('argmax', None), ('fixed_0.5', .5)]
                    if state == 'temperature':
                        rules.append(('validation_matched_recall', float(artifact['N1_threshold'])))
                    for rule, threshold in rules:
                        other = np.array([0, 2, 3, 4])
                        pred = p.argmax(1) if threshold is None else np.where(p[:, 1] >= threshold, 1, other[p[:, other].argmax(1)])
                        cm = confusion_matrix(y, pred, labels=range(5))
                        f1 = f1_score(y, pred, labels=range(5), average=None, zero_division=0)
                        tp = cm[1, 1]; declared = cm[:, 1].sum(); support = cm[1].sum()
                        row = dict(N1_AP=average_precision_score(y == 1, p[:, 1]), Macro_F1=f1.mean(),
                                   N1_F1=f1[1], N1_Precision=tp/declared if declared else 0.,
                                   N1_Recall=tp/support if support else 0., N1_FP=declared-tp)
                        for a, b, name in [(1,0,'N1_as_W'),(0,1,'W_as_N1'),(1,2,'N1_as_N2'),
                                           (2,1,'N2_as_N1'),(1,4,'N1_as_REM'),(4,1,'REM_as_N1')]:
                            row[name] = cm[a, b]
                            row[name+'_rate'] = cm[a, b]/max(1, cm[a].sum())
                        buckets.setdefault((state, rule), []).append(row)
            for (state, rule), rows in buckets.items():
                expected = next(r for r in published if r['subject'] == f'sub-{fold+1:03d}' and r['model'] == model and r['calibration'] == state and r['rule'] == rule)
                for metric in rows[0]:
                    assert np.isclose(np.mean([r[metric] for r in rows]), float(expected[metric]), rtol=0, atol=1e-12), (fold, model, state, rule, metric)
                    checks += 1
    v1 = csv_rows('eesm23_loso_per_subject.csv')
    comparisons = csv_rows('eesm23_loso_robust_vs_v1.csv')
    bootstrap_checks = 0
    for model in MODELS:
        a = {r['subject']: r for r in v1 if r['model'] == model and r['calibration'] == 'temperature' and r['rule'] == 'argmax'}
        b = {r['subject']: r for r in published if r['model'] == model and r['calibration'] == 'temperature' and r['rule'] == 'argmax'}
        assert len(a) == len(b) == 10 and a.keys() == b.keys()
        for metric in ['N1_AP', 'Macro_F1', 'N1_F1']:
            delta = np.array([float(b[s][metric])-float(a[s][metric]) for s in sorted(a)])
            rng = np.random.default_rng(20261228)
            indices = rng.integers(0, 10, (10000, 10))
            ci = np.quantile(delta[indices].mean(1), [.025, .975])
            expected = next(r for r in comparisons if r['model'] == model and r['metric'] == metric and r['calibration'] == 'temperature' and r['rule'] == 'argmax')
            np.testing.assert_allclose([delta.mean(), *ci], [float(expected['mean_delta']), float(expected['CI95_low']), float(expected['CI95_high'])], rtol=0, atol=1e-12)
            assert int((delta > 0).sum()) == int(expected['n_improved'])
            bootstrap_checks += 1
    result = dict(status='PASS', independent_numeric_comparisons=checks, paired_metric_bootstraps_verified=bootstrap_checks,
                  subject_rows=300, test_subjects=10, bootstrap_resamples=10000, nan_inf_found=False,
                  method='Independent saved-logit sklearn metrics and direct numpy paired resampling; tolerance1e-12')
    (REPORTS/'eesm23_loso_robust_independent_check.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
