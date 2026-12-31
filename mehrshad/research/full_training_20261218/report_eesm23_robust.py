"""V2 diagnostics and person-paired V2-minus-V1 bootstrap, with V1 read-only."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from subject_evaluation import load_bundle, metrics, aggregate, paired, temperature
from n1_validation_multiplier import select_multiplier, shifted_logits
import report_eesm23_loso as common

W = Path(__file__).resolve().parent
ROOT = W.parents[2]
PREFIX = 'eesm23_loso_robust'
CLASSES = ['W', 'N1', 'N2', 'N3', 'REM']


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in row:
            try: row[key] = float(row[key])
            except ValueError: pass
    return rows


def filtered(rows, model, state='temperature', rule='argmax'):
    return [{k: v for k, v in r.items() if k not in ['model', 'calibration', 'rule', 'n_seeds']}
            for r in rows if r['model'] == model and r['calibration'] == state and r['rule'] == rule]


def prediction_folder(runs, fold, model, seed):
    folder = runs/f'fold{fold:02d}'
    return folder/model if model in ['teacher', 'student_ce'] else folder/'refinements'/model/f'seed{seed}'


def check_v1_manifest(runs):
    manifest = common.read(runs/'v1_artifact_manifest.json')
    for name, info in manifest.items():
        path = ROOT/name
        assert path.stat().st_size == info['bytes'] and common.sha(path) == info['sha256'], f'V1 changed: {name}'
    return len(manifest)


def class_rows(runs, version):
    output = []
    for model in common.MODELS:
        for seed in common.SEEDS if model in common.MODELS[3:] else [0]:
            for fold in range(10):
                d = load_bundle(prediction_folder(runs, fold, model, seed)/'test_predictions.npz')
                y = d['truth']; pred = d['logits'].argmax(1)
                precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
                for i, stage in enumerate(CLASSES):
                    output.append(dict(version=version, model=model, seed=seed, subject=f'sub-{fold+1:03d}',
                                       stage=stage, precision=float(precision[i]), recall=float(recall[i]),
                                       F1=float(f1[i]), support=int(support[i]),
                                       predicted_fraction=float(np.mean(pred == i))))
    return output


def class_summary(rows):
    result = {}
    for version in ['V1', 'V2']:
        for model in common.MODELS:
            for stage in CLASSES:
                persons = []
                for sid in [f'sub-{i:03d}' for i in range(1, 11)]:
                    rr = [r for r in rows if r['version'] == version and r['model'] == model and r['stage'] == stage and r['subject'] == sid]
                    persons.append(dict(subject=sid, **{k:float(np.mean([r[k] for r in rr])) for k in ['precision', 'recall', 'F1', 'support', 'predicted_fraction']}))
                result[f'{version}/{model}/{stage}'] = aggregate(persons)
    return result


def supplementary(runs, out):
    rows = []; artifacts = []
    for fold in range(10):
        for seed in common.SEEDS:
            folder = prediction_folder(runs, fold, 'kd_full_dynamic', seed)
            validation = load_bundle(folder/'val_predictions.npz')
            t = temperature(validation['logits'], validation['truth'])
            artifact = select_multiplier(validation, t)
            # Test predictions are opened only after the validation rule is frozen.
            test = load_bundle(folder/'test_predictions.npz')
            assert set(artifact['fit_subjects']).isdisjoint(test['subjects'])
            artifacts.append(dict(fold=fold, seed=seed, test_subject=str(test['subjects'][0]), **artifact))
            for rule, multiplier in [('argmax', 1.), ('validation_macro_f1_multiplier', artifact['multiplier'])]:
                rows.append(dict(subject=str(test['subjects'][0]), seed=seed, rule=rule,
                                 **metrics(test['truth'], shifted_logits(test['logits'], t, multiplier))))
    person = []
    for rule in ['argmax', 'validation_macro_f1_multiplier']:
        for sid in sorted({r['subject'] for r in rows}):
            rr = [r for r in rows if r['rule'] == rule and r['subject'] == sid]
            person.append(dict(subject=sid, rule=rule, **{k:float(np.mean([r[k] for r in rr])) for k in rr[0] if isinstance(rr[0][k], (int, float)) and k != 'seed'}))
    summaries = {rule:aggregate([{k:v for k,v in r.items() if k != 'rule'} for r in person if r['rule'] == rule]) for rule in ['argmax', 'validation_macro_f1_multiplier']}
    common.csv_out(out/f'{PREFIX}_n1_threshold_per_subject.csv', person)
    common.csv_out(out/f'{PREFIX}_n1_threshold_artifacts.csv', [{**a, 'fit_subjects':','.join(a['fit_subjects'])} for a in artifacts])
    return dict(summary=summaries, artifacts=artifacts, note='Decision-only supplement; precision constraint holds on validation, not guaranteed on test. Shifted NLL/ECE are not standard temperature calibration results.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, default=W/'runs/eesm23_loso_robust')
    ap.add_argument('--v1', type=Path, default=W/'runs/eesm23_loso_bf16')
    ap.add_argument('--out', type=Path, default=W/'reports')
    args = ap.parse_args()
    checked = check_v1_manifest(args.runs)
    v2_protocol = common.read(args.runs/'protocol.json'); v1_protocol = common.read(args.v1/'protocol.json')
    assert v2_protocol['normalization_mode'] == 'robust_night_clip10'
    for key in ['folds', 'records', 'epochs', 'patience', 'batch', 'precision', 'refinement_seeds', 'refinement_arms', 'loss', 'amp_initial_scale', 'calibration', 'context']:
        assert v2_protocol[key] == v1_protocol[key], f'Ablation drift: {key}'
    for i in range(10):
        stats = common.read(args.runs/f'fold{i:02d}/night_normalization.json')
        split = common.read(args.runs/f'fold{i:02d}/split.json')
        for group, records in split.items():
            assert set(stats[group]) == {r['record'] for r in records}
            assert all(stats[group][r['record']] == v2_protocol['night_normalization'][r['record']] for r in records)
    # Reuse the identical V1 evaluation contract with an explicit V2-only namespace.
    argv = sys.argv
    try:
        sys.argv = ['report_eesm23_loso.py', '--runs', str(args.runs), '--out', str(args.out),
                    '--prefix', PREFIX, '--verification', str(W/'reports/eesm23_loso_robust_engine/run_verification.json')]
        common.main()
    finally: sys.argv = argv
    v2_rows = load_csv(args.out/f'{PREFIX}_per_subject.csv')
    v1_rows = load_csv(W/'reports/eesm23_loso_per_subject.csv')
    comparison = []; paired_map = {}
    for model in common.MODELS:
        for state, rule in [('raw','argmax'),('temperature','argmax'),('raw','fixed_0.5'),('temperature','fixed_0.5'),('temperature','validation_matched_recall')]:
            a = filtered(v1_rows, model, state, rule); b = filtered(v2_rows, model, state, rule)
            assert len(a) == len(b) == 10
            result = paired(a, b); paired_map[f'{model}/{state}/{rule}'] = result
            for metric, values in result.items():
                comparison.append(dict(model=model, calibration=state, rule=rule, metric=metric,
                                       mean_delta=values['mean_delta'], CI95_low=values['CI95'][0], CI95_high=values['CI95'][1],
                                       n_improved=values['n_improved'], n_subjects=10, direction=values['direction']))
    # Confirm identical test sample identities for every arm/seed across versions.
    for fold in range(10):
        for model in common.MODELS:
            for seed in common.SEEDS if model in common.MODELS[3:] else [0]:
                a = load_bundle(prediction_folder(args.v1, fold, model, seed)/'test_predictions.npz')
                b = load_bundle(prediction_folder(args.runs, fold, model, seed)/'test_predictions.npz')
                assert all(np.array_equal(a[k], b[k]) for k in ['subjects', 'records', 'epoch_ids', 'truth'])
    common.csv_out(args.out/f'{PREFIX}_vs_v1.csv', comparison)
    classes = class_rows(args.v1, 'V1') + class_rows(args.runs, 'V2')
    common.csv_out(args.out/f'{PREFIX}_per_class.csv', classes)
    class_stats = class_summary(classes)
    extra = supplementary(args.runs, args.out)
    data = common.read(args.out/f'{PREFIX}_complete_analysis.json')
    data.update(paired_vs_v1=paired_map, per_class=class_stats, n1_validation_supplement=extra,
                v1_files_unchanged=checked, intervention='Per-night median/IQR scaling + clip10; also applies before dynamic feature extraction')
    (args.out/f'{PREFIX}_complete_analysis.json').write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    text = ['','## مقایسهٔ زوجی V2 − V1','',
            'واحد اختلاف‌ها واحد درصد است. CI از ۱۰۰۰۰ bootstrap زوجی همان ۱۰ فرد به دست آمده؛ بذرها درون فرد میانگین شده‌اند.','',
            '|مدل|ΔAP [CI]؛ بهتر/۱۰|ΔMacro-F1 [CI]؛ بهتر/۱۰|ΔN1-F1 [CI]؛ بهتر/۱۰|','|---|---|---|---|']
    for model in common.MODELS:
        result = paired_map[f'{model}/temperature/argmax']
        cells = [f'{100*result[k]["mean_delta"]:+.2f} [{100*result[k]["CI95"][0]:+.2f}, {100*result[k]["CI95"][1]:+.2f}]؛ {result[k]["n_improved"]}/10' for k in ['N1_AP','Macro_F1','N1_F1']]
        text.append('|'+model+'|'+'|'.join(cells)+'|')
    text += ['','## F1 و Recall پنج کلاس، با وزن برابر افراد','',
             'هر سلول F1 / Recall است؛ معیارها پس از میانگین بذرها درون هر فرد، روی افراد میانگین شده‌اند.','',
             '|نسخه و مدل|'+'|'.join(CLASSES)+'|','|---|'+'---|'*5]
    for version in ['V1','V2']:
        for model in common.MODELS:
            cells = [f'{100*class_stats[f"{version}/{model}/{c}"]["F1"]["mean"]:.2f} / {100*class_stats[f"{version}/{model}/{c}"]["recall"]["mean"]:.2f}' for c in CLASSES]
            text.append('|'+version+' '+model+'|'+'|'.join(cells)+'|')
    text += ['','## مقایسهٔ فردبه‌فرد Macro-F1؛ V1 → V2','',
             '|فرد|'+'|'.join(common.MODELS)+'|','|---|'+'---|'*6]
    for sid in [f'sub-{i:03d}' for i in range(1,11)]:
        cells=[]
        for model in common.MODELS:
            a=next(r for r in filtered(v1_rows,model) if r['subject']==sid)
            b=next(r for r in filtered(v2_rows,model) if r['subject']==sid)
            cells.append(f'{100*a["Macro_F1"]:.2f} → {100*b["Macro_F1"]:.2f}')
        text.append('|'+sid+'|'+'|'.join(cells)+'|')
    text += ['','## مکمل تصمیم N1 صرفاً با validation','',
             'این جدول جداست و هیچ عدد argmax جدول اصلی را تغییر نمی‌دهد. ضریب odds کلاس N1 از شبکهٔ ثابت ۸۱تایی ۰٫۲۵ تا ۴، با هدف Macro-F1 برابر افراد validation و محدودیت Precision ≥ max(۲۰٪، Precision پایهٔ validation) انتخاب شد. نبود گزینهٔ مجاز یعنی حفظ تصمیم پایه. تضمین Precision روی test وجود ندارد.','',
             '|قاعده Full Dynamic|Macro-F1|N1-F1|Precision|Recall|FP هر فرد|','|---|---|---|---|---|---|']
    for rule, values in extra['summary'].items():
        text.append('|'+rule+'|'+'|'.join(f'{(1 if k=="N1_FP" else 100)*values[k]["mean"]:.2f}' for k in ['Macro_F1','N1_F1','N1_Precision','N1_Recall','N1_FP'])+'|')
    teacher_delta=paired_map['teacher/temperature/argmax']['Macro_F1']
    raw_delta=paired_map['kd_raw/temperature/argmax']['Macro_F1']
    full_delta=paired_map['kd_full_dynamic/temperature/argmax']['Macro_F1']
    supplement_delta=extra['summary']['validation_macro_f1_multiplier']['Macro_F1']['mean']-extra['summary']['argmax']['Macro_F1']['mean']
    text+=['','## نتیجهٔ محدود این ablation','',
           f'Teacher نسبت به V1 به‌طور میانگین {100*teacher_delta["mean_delta"]:+.2f} واحد درصد Macro-F1 تغییر کرده است؛ CI [{100*teacher_delta["CI95"][0]:+.2f}, {100*teacher_delta["CI95"][1]:+.2f}].', '',
           'این تغییر میانگین به معنای حل مشکل تمام افراد نیست: مقدار فرد 005 و افت‌های فردی جدول باید همراه نتیجهٔ کل خوانده شوند.']
    if raw_delta['CI95'][0]<=0<=raw_delta['CI95'][1] and full_delta['CI95'][0]<=0<=full_delta['CI95'][1]:
        text+=['','CI بهبود Macro-F1 مدل KD خام و Full Dynamic نسبت به V1 هر دو صفر را شامل می‌شوند؛ برتری عمومی مسیر گوش از این اجرا اثبات نشده است.']
    text+=['',f'مکمل validation-tuned به‌طور میانگین {100*supplement_delta:+.2f} واحد درصد Macro-F1 روی test تغییر داده است. نتیجهٔ اصلی همچنان argmax باقی می‌ماند و این مشاهده مجوز تنظیم دوبارهٔ grid روی test نیست.']
    text += ['','## قرارداد نرمال‌سازی و حفاظت V1','',
             f'هش و اندازهٔ هر {checked} فایل V1، شامل checkpointها، پیش‌بینی‌ها و سه گزارش محافظت‌شده، قبل و بعد بررسی و یکسان‌اند. آمار نرمال‌سازی هر شب و کانال در پروتکل و فایل هر fold ثبت است. scaler ویژگی‌ها فقط با train برازش شده است.','',
             'این ablation مجموعهٔ scaling و clipping را با هم می‌سنجد؛ سهم مستقل آن دو جدا نمی‌شود. آمار کل شب test بدون برچسب استفاده می‌شود، پس سامانه آفلاین است و causal online نیست. IAF و تاریخچهٔ ویژگی‌ها همچنان در ابتدای شب و gap reset می‌شوند؛ این ویژگی، وابستگی نرمال‌سازی به کل شب را حذف نمی‌کند. این V2 پس از مشاهدهٔ V1 طراحی شده و تأیید خارجی مستقل نیست.']
    path=args.out/f'{PREFIX}_report_fa.md'
    original=path.read_text(encoding='utf8').replace('# نتایج کامل EESM23 با LOSO ده‌دوری','# نتایج EESM23 LOSO V2؛ Robust Night + Clip10',1)
    original=original.replace('هر ۳۰ آموزش عمیق،', 'در V2 هر ۳۰ آموزش عمیق،')
    path.write_text(original+'\n'.join(text)+'\n',encoding='utf8')
    assert check_v1_manifest(args.runs)==checked
    print('V2 diagnostics PASS: paired10 persons, unchanged V1 artifacts, class metrics and validation-only decision supplement')


if __name__ == '__main__':
    main()
