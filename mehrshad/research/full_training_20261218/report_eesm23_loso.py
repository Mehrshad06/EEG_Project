"""Frozen LOSO diagnostics with equal person weight and no seed selection.

Each refinement's three seed metrics are averaged inside each test person.
Bootstrap resamples those ten persons, never epochs or seeds as independent units.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.special import softmax
from subject_evaluation import load_bundle, calibrate, metrics, aggregate, paired

W=Path(__file__).resolve().parent
MODELS=['teacher','student_ce','kd_raw','kd_control','kd_alpha_direct','kd_full_dynamic']
SEEDS=[433,434,435]
MAIN=['N1_AP','Macro_F1','N1_F1','N1_Precision','N1_Recall','N1_FP']
ERRORS=['N1_as_W','W_as_N1','N1_as_N2','N2_as_N1','N1_as_REM','REM_as_N1']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(4*1024*1024):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def csv_out(path,rows):
    assert rows
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

def format_metric(value,count=False):
    factor=1 if count else 100
    lo,hi=value['CI95']
    return f"{factor*value['mean']:.2f} ± {factor*value['std']:.2f} [{factor*lo:.2f}, {factor*hi:.2f}]"

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs',type=Path,default=W/'runs/eesm23_loso_bf16');ap.add_argument('--out',type=Path,default=W/'reports');ap.add_argument('--prefix',default='eesm23_loso');ap.add_argument('--verification',type=Path,default=W/'reports/run_verification.json');args=ap.parse_args()
    if args.runs.name=='eesm23_loso_robust':assert args.prefix=='eesm23_loso_robust','Never overwrite V1 report names'
    assert Path(args.prefix).name==args.prefix
    def destination(suffix):return args.out/(args.prefix+suffix)
    args.out.mkdir(parents=True,exist_ok=True)
    protocol=read(args.runs/'protocol.json');root=W.parents[2]
    assert not protocol['smoke']
    assert all(sha(root/k)==v for k,v in protocol['source_hashes'].items()),'Source drift'
    assert all(sha(Path(r['folder'])/name)==value for r in protocol['records'] for name,value in r['hashes'].items()),'Input drift'
    locked=read(W/'runs/nested20/protocol.json')['source']
    ostad=read(root/'mehrshad/docs/ostad_hashes_before.json')
    integrity=dict(sleep_edf={k:sha(root/k)==v for k,v in locked.items()},ostad={k:sha(root/'Ostad'/k)==v for k,v in ostad.items()})
    assert len(locked)==5 and all(integrity['sleep_edf'].values()) and all(integrity['ostad'].values()),'Protected-file integrity failed'
    folds=protocol['folds'];assert len(folds)==10
    full_rows=[];calibration_rows=[];seen=[];clock=[];frozen_checks={};kd_inference_checks=[];epochs=0;deep_count=0
    for fold in folds:
        i=fold['fold'];folder=args.runs/f'fold{i:02d}'
        marker=read(folder/'complete.json');assert not marker['smoke']
        sid=fold['test_subjects'][0];assert sid not in seen;seen.append(sid)
        split=read(folder/'split.json');groups=[set(r['subject'] for r in split[k]) for k in ['train','val','test']]
        assert [len(g) for g in groups]==[7,2,1] and not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        assert groups[0]==set(fold['train_subjects']) and groups[1]==set(fold['val_subjects']) and groups[2]=={sid}
        assert read(folder/'train_stats.json')['fit_subjects']==sorted(groups[0])
        frozen=read(folder/'frozen_deep.json');assert all(sha(folder/arm/'best.pt')==value for arm,value in frozen.items());frozen_checks[str(i)]=frozen
        ref=load_bundle(folder/'refinements/kd_raw/seed0/val_predictions.npz');target=metrics(ref['truth'],ref['logits'])['N1_Recall']
        direct=load_bundle(folder/'student_kd/test_predictions.npz');prior=load_bundle(folder/'refinements/kd_raw/seed0/test_predictions.npz')
        assert all(np.array_equal(direct[k],prior[k]) for k in ['truth','subjects','records','epoch_ids'])
        kd_inference_checks.append(dict(fold=i,max_probability_difference=float(np.max(np.abs(softmax(direct['logits'],axis=1)-softmax(prior['logits'],axis=1)))),argmax_disagreement_rate=float(np.mean(direct['logits'].argmax(1)!=prior['logits'].argmax(1)))))
        reference_ids=None
        for model in MODELS:
            for seed in SEEDS if model in ['kd_control','kd_alpha_direct','kd_full_dynamic'] else [0]:
                arm=folder/model if model in ['teacher','student_ce'] else folder/'refinements'/model/f'seed{seed}'
                val=load_bundle(arm/'val_predictions.npz');test=load_bundle(arm/'test_predictions.npz')
                assert set(val['subjects'])==groups[1] and set(test['subjects'])=={sid}
                alignment=tuple(tuple(test[k].tolist()) for k in ['subjects','records','epoch_ids','truth'])
                if reference_ids is None:reference_ids=alignment;epochs+=len(test['truth'])
                else:assert alignment==reference_ids,'Test epoch/label mismatch across models'
                artifact,rows=calibrate(val,test,target)
                if model not in ['teacher','student_ce']:
                    saved=read(folder/'refinement_calibration.json')[model+'_'+str(seed)]
                    assert artifact==saved,'Calibration artifact mismatch'
                calibration_rows.append(dict(fold=i,model=model,seed=seed,test_subject=sid,**artifact))
                for row in rows:full_rows.append(dict(fold=i,model=model,seed=seed,**row))
        for arm in ['teacher','student_ce','student_kd']:
            deep_count+=1;hist=read(folder/arm/'history.json');clock.extend(r['seconds'] for r in hist)
            assert hist and all(np.isfinite(r['loss']) and all(np.isfinite(v) for v in r['validation'].values()) for r in hist)
    assert len(set(seen))==10 and epochs==12226 and deep_count==30
    verification=read(args.verification)
    assert verification['status']=='PASS' and verification['folds']==list(range(10))
    runtime=dict(deep_epoch_seconds=sum(clock),final_invocation_seconds=verification['seconds'],final_invocation_peak_allocated_VRAM_bytes=verification['peak_allocated_VRAM_bytes'],final_invocation_peak_reserved_VRAM_bytes=verification['peak_reserved_VRAM_bytes'])
    journal_path=args.runs/'execution_journal.json'
    if journal_path.exists():
        journal=read(journal_path)
        finished=datetime.fromtimestamp(args.verification.stat().st_mtime).astimezone()
        runtime.update(journal,finished_local=finished.isoformat(),calendar_elapsed_seconds=(finished-datetime.fromisoformat(journal['initial_process_created_local'])).total_seconds())
    # Keep seed-level observations, but form inferential units at person level.
    numeric=[k for k,v in full_rows[0].items() if isinstance(v,(int,float)) and k not in ['fold','seed']]
    buckets={}
    for row in full_rows:
        key=(row['model'],row['subject'],row['calibration'],row['rule'])
        buckets.setdefault(key,[]).append(row)
    subject_rows=[]
    for (model,subject,state,rule),rows in buckets.items():
        assert len(rows)==(3 if model in ['kd_control','kd_alpha_direct','kd_full_dynamic'] else 1)
        subject_rows.append(dict(model=model,subject=subject,calibration=state,rule=rule,n_seeds=len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in numeric}))
    summaries=[];summary_map={};delta_map={};paired_rows=[]
    def selected(model,state,rule):return [{k:v for k,v in r.items() if k not in ['model','calibration','rule','n_seeds']} for r in subject_rows if r['model']==model and r['calibration']==state and r['rule']==rule]
    for model in MODELS:
        for state,rule in [('raw','argmax'),('raw','fixed_0.5'),('temperature','argmax'),('temperature','fixed_0.5'),('temperature','validation_matched_recall')]:
            rows=selected(model,state,rule);assert len(rows)==10
            sums=aggregate(rows);summary_map[model+'/'+state+'/'+rule]=sums
            line=dict(model=model,calibration=state,rule=rule,n_subjects=10)
            for metric,values in sums.items():
                for stat in ['mean','std','median','IQR']:line[metric+'_'+stat]=values[stat]
                line[metric+'_CI95_low'],line[metric+'_CI95_high']=values['CI95']
            summaries.append(line)
            deltas=paired(selected('kd_control',state,rule),rows);delta_map[model+'/'+state+'/'+rule]=deltas
            for metric,values in deltas.items():paired_rows.append(dict(model=model,reference='kd_control',calibration=state,rule=rule,metric=metric,**values))
    calibration_export=[]
    for row in calibration_rows:
        calibration_export.append({**row,'fit_subjects':','.join(row['fit_subjects'])})
    csv_out(destination('_summary.csv'),summaries)
    csv_out(destination('_per_subject.csv'),subject_rows)
    csv_out(destination('_per_seed.csv'),full_rows)
    csv_out(destination('_calibration.csv'),calibration_export)
    csv_out(destination('_paired_vs_control.csv'),paired_rows)
    errors=[{k:r[k] for k in ['model','subject','calibration','rule',*ERRORS,*[e+'_rate' for e in ERRORS]]} for r in subject_rows]
    csv_out(destination('_pairwise_errors.csv'),errors)
    temperatures={m:[r['T'] for r in calibration_rows if r['model']==m] for m in MODELS}
    report=dict(complete_10fold=True,test_subjects=seen,test_epochs=epochs,deep_models=deep_count,bootstrap_resamples=10000,bootstrap_unit='person; average seeds within person',scope='offline LOSO on previously studied public cohort; conditional on fitted models',summary=summary_map,paired_vs_control=delta_map,temperatures=temperatures,deep_epoch_seconds=sum(clock),frozen_checks=frozen_checks,kd_inference_checks=kd_inference_checks,protected_integrity=integrity,runtime=runtime)
    (destination('_complete_analysis.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    text=['# نتایج کامل EESM23 با LOSO ده‌دوری','',
          '۱۹ شب و ۱۲٬۲۲۶ اپک از ۱۰ فرد با ۷ فرد آموزش، دو فرد validation و یک فرد آزمون در هر دور ارزیابی شدند. هر فرد فقط یک بار outer test است. مدل‌های refinement در هر فرد با میانگین معیارهای سه بذر ترکیب شده‌اند. این کار ensemble احتمال‌ها نیست. همهٔ bootstrapها روی ۱۰ فرد با ۱۰۰۰۰ بازنمونه‌گیری انجام شده‌اند.','',
          'اعداد معیارها درصدند. FP تعداد متوسط مثبت کاذب هر فرد است. نمایش جدول میانگین ± انحراف معیار و [فاصلهٔ اطمینان ۹۵٪] است. مطالعه آفلاین است و استفادهٔ قبلی از cohort برای توسعه، با این ارزیابی به آزمون خارجی تازه تبدیل نمی‌شود.','',
          '## مقایسهٔ اصلی پس از Temperature Scaling','',
          '|مدل|N1 AP|Macro-F1|N1-F1|Precision|Recall|FP|','|---|---|---|---|---|---|---|']
    for m in MODELS:
        s=summary_map[m+'/temperature/argmax'];text.append('|'+m+'|'+'|'.join(format_metric(s[k],k=='N1_FP') for k in MAIN)+'|')
    text+=['','## اختلاف با kd_control','',
           'اختلاف‌ها برحسب واحد درصد هستند. تعداد افراد بهترشده برای AP و Macro-F1 جدا آمده است.','',
           '|مدل|ΔAP و CI|بهبود AP|ΔMacro-F1 و CI|بهبود MF1|','|---|---|---|---|---|']
    for m in MODELS:
        ds=delta_map[m+'/temperature/argmax'];a=ds['N1_AP'];b=ds['Macro_F1']
        def diff(v):return f'{100*v["mean_delta"]:+.2f} [{100*v["CI95"][0]:+.2f}, {100*v["CI95"][1]:+.2f}]'
        text.append(f'|{m}|{diff(a)}|{a["n_improved"]}/10|{diff(b)}|{b["n_improved"]}/10|')
    text+=['','## تفکیک بهبود آلفا از اثر کالیبراسیون','',
           '|مدل|AP خام|AP کالیبره|ΔAP خام نسبت به control و CI|','|---|---|---|---|']
    for m in MODELS:
        raw=summary_map[m+'/raw/argmax']['N1_AP'];post=summary_map[m+'/temperature/argmax']['N1_AP']
        delta=delta_map[m+'/raw/argmax']['N1_AP']
        text.append(f'|{m}|{100*raw["mean"]:.2f}|{100*post["mean"]:.2f}|{diff(delta)}|')
    raw_delta=delta_map['kd_full_dynamic/raw/argmax']['N1_AP']
    if raw_delta['CI95'][0]<=0<=raw_delta['CI95'][1]:
        text+=['','CI اختلاف AP خام Full Dynamic شامل صفر است؛ بنابراین شواهد بهبود رتبه‌بندی پیش از کالیبراسیون هنوز قطعی نیست. AP کالیبره به تغییر دما هم وابسته است.']
    text+=['','## آستانهٔ مشترک از نظر هدف recall در validation','',
           'همهٔ روش‌ها recall هدف یکسان kd_raw را در validation دارند؛ recall واقعی test الزاماً برابر نمی‌شود.','',
           '|مدل|N1 Precision|N1 Recall|FP متوسط هر فرد|','|---|---|---|---|']
    for m in ['kd_control','kd_alpha_direct','kd_full_dynamic']:
        s=summary_map[m+'/temperature/validation_matched_recall']
        text.append(f'|{m}|{100*s["N1_Precision"]["mean"]:.2f}|{100*s["N1_Recall"]["mean"]:.2f}|{s["N1_FP"]["mean"]:.2f}|')
    text+=['','## کالیبراسیون روی آزمون دیده‌نشده','',
           '|مدل|بازهٔ T|NLL قبل→بعد|Brier قبل→بعد|ECE قبل→بعد|','|---|---|---|---|---|']
    for m in MODELS:
        a=summary_map[m+'/raw/argmax'];b=summary_map[m+'/temperature/argmax'];ts=temperatures[m]
        text.append(f'|{m}|{min(ts):.3f} تا {max(ts):.3f}|'+'|'.join(f'{a[k]["mean"]:.4f} → {b[k]["mean"]:.4f}' for k in ['NLL','Brier','ECE'])+'|')
    text+=['','T فقط روی دو فرد validation هر دور برازش شده است. آستانهٔ matched-recall نیز فقط از validation و recall مشترک kd_raw به دست آمده و سپس ثابت روی test اعمال شده است. جداول کامل argmax، آستانهٔ ۰٫۵ و آستانهٔ frozen در CSV هستند.','',
           '## خطاهای N1 پس از کالیبراسیون','',
           '|مدل|N1→W|W→N1|N1→N2|N2→N1|N1→REM|REM→N1|','|---|---|---|---|---|---|---|']
    for m in MODELS:
        s=summary_map[m+'/temperature/argmax'];text.append('|'+m+'|'+'|'.join(f'{100*s[k+"_rate"]["mean"]:.2f}%' for k in ERRORS)+'|')
    text+=['','نرخ هر جهت با تعداد واقعی کلاس مبدأ محاسبه شده است. count هر فرد نیز در CSV خطاها ذخیره شده است.','',
           '## تمام افراد آزمون','',
           'هر سلول AP / Macro-F1 است.','',
           '|فرد|'+'|'.join(MODELS)+'|','|---|'+'---|'*len(MODELS)]
    for sid in sorted(seen):
        cells=[]
        for m in MODELS:
            r=next(r for r in subject_rows if r['model']==m and r['subject']==sid and r['calibration']=='temperature' and r['rule']=='argmax')
            cells.append(f'{100*r["N1_AP"]:.2f} / {100*r["Macro_F1"]:.2f}')
        text.append('|'+sid+'|'+'|'.join(cells)+'|')
    best_macro=max(MODELS,key=lambda m:summary_map[m+'/temperature/argmax']['Macro_F1']['mean'])
    best_n1=max(MODELS,key=lambda m:summary_map[m+'/temperature/argmax']['N1_F1']['mean'])
    winner_note='این دو معیار یک برندهٔ مشترک دارند.' if best_macro==best_n1 else 'این دو معیار یک برندهٔ مشترک ندارند.'
    head_gain=100*(summary_map['kd_control/temperature/argmax']['Macro_F1']['mean']-summary_map['kd_raw/temperature/argmax']['Macro_F1']['mean'])
    alpha_gain=100*delta_map['kd_full_dynamic/temperature/argmax']['Macro_F1']['mean_delta']
    text+=['','## برداشت محدود از این اجرا','',
           f'بالاترین Macro-F1 میانگین مربوط به {best_macro} و بالاترین N1-F1 مربوط به {best_n1} است؛ {winner_note} سر کنترل نسبت به KD خام {head_gain:.2f} واحد درصد Macro-F1 اضافه کرده، در برابر {alpha_gain:.2f} واحد درصد افزایش افزودهٔ Full Dynamic نسبت به کنترل. کل پیشرفت را نباید به آلفا نسبت داد.','',
           'کالیبراسیون بر پایهٔ NLL انتخاب می‌شود؛ کاهش NLL تضمین کاهش ECE یا افزایش F1 نیست. CIها بر پیش‌بینی‌های همین مدل‌ها شرط دارند و برای اثبات انتقال‌پذیری، تکرار از پیش ثبت‌شده روی دادهٔ مستقل لازم است.']
    text+=['','## سلامت و محدودیت‌ها','',
           'هش هر پنج فایل قفل‌شدهٔ Sleep-EDF و فایل‌های Ostad با مبنای اصلی تطبیق دارد. اجرای ناقص FP16 از همهٔ این نتایج کنار گذاشته شده است.','',
           'هر ۳۰ آموزش عمیق، ۱۰ marker تکمیل، split افراد، هش ورودی و checkpointهای فریز‌شده، هم‌ترازی اپک و برچسب بین روش‌ها، کالیبراسیون صرفاً validation و متناهی‌بودن loss و metric بررسی شدند. خام KD در جدول از prior ثابت مرحلهٔ refinement است. خروجی مستقل student_kd نیز ذخیره است. اختلاف محاسبهٔ mixed precision و float32 به‌صورت max_probability_difference و argmax_disagreement_rate برای هر دور در JSON ثبت شده است.','',
           'وزن‌های سرها با بذرهای ثابت از پیش تعیین شده‌اند و بر اساس test انتخاب نشده‌اند. فاصلهٔ اطمینان به پیش‌بینی‌های آموزش‌یافته شرط دارد و عدم‌قطعیت ناشی از آموزش دوباره یا انتخاب ایده را اندازه نمی‌گیرد. کانال گوش RT−LT به هر دو گوش نیاز دارد. fallback C3−M2 یک شب و حذف فایل خراب sub-006/ses-002 محفوظ است.','',
           f'مجموع زمان epochهای عمیق ثبت‌شده {sum(clock)/3600:.3f} ساعت است. run_verification.seconds فقط زمان آخرین فراخوانی پس از resume است؛ زمان کل آموزش محسوب نمی‌شود. تفکیک زمانی و اوج VRAM در runtime فایل JSON کامل ذخیره شده است.']
    if 'calendar_elapsed_seconds' in runtime:
        text+=['',f'زمان تقویمی از شروع BF16 تا پایان، با احتساب وقفهٔ اجرا، {runtime["calendar_elapsed_seconds"]/3600:.3f} ساعت است؛ اجرای ناقص FP16 در این عدد نیست. زمان دقیق خروج فرایند اولیه مشاهده نشده است.']
    (destination('_report_fa.md')).write_text('\n'.join(text)+'\n',encoding='utf8')
    print('Verified10 subjects,19 nights,12226 epochs,30 deep models; full reports written',flush=True)

if __name__=='__main__':main()
