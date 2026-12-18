"""Compare protocols explicitly; never rank heterogeneous test cohorts together."""
from pathlib import Path
import json,csv,sys
import numpy as np
ROOT=Path(r'C:\0Me\EEG_Project');WORK=ROOT/'mehrshad/research/full_training_20261218';OLD=ROOT/'mehrshad/research/n1_kd_20261216';OUT=WORK/'reports';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(OLD))
import kd_pipeline as p
ARMS=['teacher','student_ce','student_kd']
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def confusion_metrics(c):
    c=np.asarray(c);diag=np.diagonal(c,axis1=-2,axis2=-1);support=c.sum(-1);pred=c.sum(-2);f=np.divide(2*diag,support+pred,out=np.zeros_like(diag,dtype=float),where=(support+pred)>0);return f.mean(-1),f[...,1]
def main():
    rows=[];details={};old=ROOT/'mehrshad/sleep_staging/research_report_20261116/all_results.csv'
    for r in csv.DictReader(old.open(encoding='utf-8-sig')):
        rows.append(dict(protocol='Historical holdout SC+ST',model=r['name'],input='see historical model card',test_subjects=20,test_epochs=46211,accuracy=r.get('test_accuracy'),macro_f1=r.get('test_macro_f1'),N1_f1=r.get('N1_f1'),kappa=r.get('test_kappa'),status='historical; previously exposed holdout',direct_comparison_group='historical66'))
    for r in read(OLD/'reports/corrected_kd_results.json'):
        rows.append(dict(protocol='EDF20 fixed12/4/4 pilot',model=r['normalization']+'/'+r['model'],input='scalp EEG+EOG' if r['model']=='teacher' else 'scalp EEG',test_subjects=4,test_epochs=r['test_epochs'],accuracy=r['test_accuracy'],macro_f1=r['test_macro_f1'],N1_f1=r['test_N1_f1'],kappa=r['test_kappa'],status='historical pilot; max12epochs; exposed cohort',direct_comparison_group='pilot10'))
    base=WORK/'runs/nested20';complete=(base/'complete.json').exists()
    if complete:
        arrays={};subject_conf={}
        for arm in ARMS:
            parts=[];per=[];seen=[]
            for k in range(1,21):
                folder=base/f'fold{k:02d}'/arm;r=read(folder/'outer_result.json');a=dict(np.load(folder/'outer_predictions.npz'));ids=np.unique(a['subjects']);assert len(ids)==1 and ids[0] not in seen;seen.extend(ids);assert len(a['truth'])==len(a['prob']);per.append(r);parts.append(a)
            y=np.concatenate([a['truth'] for a in parts]);pr=np.concatenate([a['prob'] for a in parts]);sid=np.concatenate([a['subjects'] for a in parts]);rec=np.concatenate([a['records'] for a in parts]);eps=np.concatenate([a['epoch_ids'] for a in parts]);assert len(set(zip(rec,eps)))==len(y)
            arrays[arm]=(y,sid,rec,eps);cm=np.array([r['metrics']['confusion'] for r in per]);subject_conf[arm]=cm;m=p.metrics(y,pr.argmax(1));rng=np.random.default_rng(20261218);indices=rng.integers(0,20,(5000,20));mf,n1=confusion_metrics(cm[indices].sum(1));ci={'macro_f1':np.quantile(mf,[.025,.975]).tolist(),'N1_f1':np.quantile(n1,[.025,.975]).tolist()};details['nested20/'+arm]=dict(pooled=m,subject_bootstrap95=ci,per_fold=per,subject_mean_macro_f1=float(np.mean([r['metrics']['macro_f1'] for r in per])));rows.append(dict(protocol='EDF20 nested20 16/3/1',model='GN/'+arm,input='scalp EEG+EOG' if arm=='teacher' else 'scalp EEG',test_subjects=20,test_epochs=len(y),accuracy=m['accuracy'],macro_f1=m['macro_f1'],N1_f1=m['per_stage_f1'][1],kappa=m['kappa'],status='complete; max40epochs; historical cohort exposure',direct_comparison_group='nested20_three_arms'))
        for arm in ARMS[1:]:
            for a,b in zip(arrays['teacher'],arrays[arm]):np.testing.assert_array_equal(a,b)
        rng=np.random.default_rng(20261218);idx=rng.integers(0,20,(5000,20));ce=subject_conf['student_ce'];kd=subject_conf['student_kd'];a,b=confusion_metrics(ce[idx].sum(1));c,d=confusion_metrics(kd[idx].sum(1));mf0,n10=confusion_metrics(ce.sum(0));mf1,n11=confusion_metrics(kd.sum(0));details['nested20/paired_KD_minus_CE']=dict(macro_f1_delta=float(mf1-mf0),macro_f1_CI95=np.quantile(c-a,[.025,.975]).tolist(),N1_f1_delta=float(n11-n10),N1_f1_CI95=np.quantile(d-b,[.025,.975]).tolist(),method='5000 paired subject bootstrap resamples; conditional on fitted predictions; does not cover retraining/model-selection uncertainty; descriptive post-selection CV, not independent external validation')
    else:
        for arm in ARMS:rows.append(dict(protocol='EDF20 nested20 16/3/1',model='GN/'+arm,input='scalp EEG+EOG' if arm=='teacher' else 'scalp EEG',status='RUNNING; no outer scores released',direct_comparison_group='nested20_three_arms'))
    base=WORK/'runs/eesm23';eesm_complete=(base/'complete.json').exists()
    for arm in ARMS:
        r=dict(protocol='EESM23 6/2/2 subjects',model='GN/'+arm,input='scalp C4-M1/C3-M2+EOG' if arm=='teacher' else 'ear RT-LT',test_subjects=2,direct_comparison_group='eesm23_three_arms')
        if eesm_complete:
            m=read(base/arm/'test_result.json');v=m['metrics'];details['eesm23/'+arm]=m;r.update(test_epochs=v['epochs'],accuracy=v['accuracy'],macro_f1=v['macro_f1'],N1_f1=v['per_stage_f1'][1],kappa=v['kappa'],status='complete; 2test subjects; nights after fixed QC; no population claim')
        else:r.update(status='PENDING; preparation/training/test not all complete')
        rows.append(r)
    fields=['protocol','model','input','test_subjects','test_epochs','accuracy','macro_f1','N1_f1','kappa','status','direct_comparison_group']
    with (OUT/'all_protocol_results.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    p.save(OUT/'full_results.json',dict(nested20_complete=complete,eesm23_complete=eesm_complete,rows=rows,details=details))
    def percent(v):return '—' if v is None or v=='' else f'{float(v)*100:.2f}'
    text='# مقایسهٔ آموزش کامل، مدل‌های قبلی و EESM\n\n'
    if (WORK/'STATUS.json').exists():
        progress=read(WORK/'STATUS.json').get('progress',{})
        text+='پیشرفت ثبت‌شده: '+str(progress.get('cv_completed_arms',0))+' از ۶۰ آموزش CV کامل؛ '+str(progress.get('cv_completed_folds',0))+' از ۲۰fold کامل؛ '+str(progress.get('eesm_prepared_nights',0))+' از ۲۰ شب EESM آماده. این شمارنده شامل امتیاز test نیست.\n\n'
    text+='وضعیت اجرای ۲۰fold: '+('تکمیل‌شده' if complete else '**در حال اجرا؛ عدد نهایی هنوز موجود نیست**')+'؛ EESM23: '+('تکمیل‌شده' if eesm_complete else '**هنوز تکمیل نشده**')+'.\n\n'
    text+='آزمایش اصلی ۲۰fold شامل ۶۰ آموزش (سه مدل × ۲۰fold)، هر بار ۱۶ فرد train، سه val و یک test است. همهٔ شب‌های هر فرد کنار هم‌اند؛ سقف ۴۰ epoch، patience=8، batch=4 و انتخاب checkpoint فقط با macro-F1 اعتبارسنجی است. test هر fold تا فریز تمام ۶۰ checkpoint خوانده نمی‌شود. این cohort قبلاً در پروژه دیده شده؛ اعداد بازتولید مستقل خارجی نیستند.\n\n'
    text+='EESM23 شامل ۲۰ شب زوج گوش/PSG از ۱۰ فرد است؛ تقسیم ثابت ۶train/۲val/۲test. student تنها RT-LT و teacher از C4-M1 با جایگزین C3-M2 بر اساس QC و EOG دارد؛ مدل از صفر آموزش می‌بیند. آمار نرمال‌سازی فقط از train است. پیش‌پردازش آفلاین، فیلتر ۰٫۳–۴۰هرتز، نرخ ۱۰۰هرتز و اپک۳۰ثانیه است. دو تریگر پایانی برای هم‌زمان‌سازی شب استفاده و خارج از آن حذف می‌شود؛ تریگرهای مقدماتی ویدئو ناسازگار بودند. انتخابگر stage یا تنظیم مدل از test استفاده نمی‌کند.\n\n'
    text+='جدول گروه‌های مستقل را کنار هم نشان می‌دهد؛ رتبه‌بندی مشترک آن‌ها معتبر نیست. teacher چندورودی و student تک‌ورودی‌اند؛ مقایسهٔ مستقیم اثر KD بین دو student در یک گروه انجام می‌شود. دو فرد آزمون EESM برای ادعای تعمیم جمعیتی کافی نیست.\n\n'
    text+='|پروتکل|مدل|دقت٪|MF1٪|N1-F1٪|وضعیت|\n|---|---|---|---|---|---|\n'
    selected=[r for r in rows if r['direct_comparison_group']!='historical66' and r['direct_comparison_group']!='pilot10']
    selected += [r for r in rows if r['direct_comparison_group']=='pilot10']
    selected += [r for r in rows if r['direct_comparison_group']=='historical66' and (r['model'] in ['boundary_gru20','ours_alpha'] or r['model'].startswith('boundary_gru20__base_'))]
    for r in selected:text+='|'+ '|'.join([r['protocol'],r['model'],percent(r.get('accuracy')),percent(r.get('macro_f1')),percent(r.get('N1_f1')),r['status']])+'|\n'
    if 'nested20/paired_KD_minus_CE' in details:text+='\nاختلاف زوجی KD−CE با bootstrap افراد:\n\n```json\n'+json.dumps(details['nested20/paired_KD_minus_CE'],indent=2)+'\n```\n'
    text+='\nکل ۸۲ ردیف در all_protocol_results.csv است؛ مقدارهای CSV کسر۰تا۱ هستند. جدول شامل ۶۶ ردیف تاریخی، ۱۰ پایلوت و شش ردیف جدید است؛ تا اتمام اجراها خانه‌های جدید خالی‌اند.\n\nمنابع: [دادهٔ رسمی EESM23](https://openneuro.org/datasets/ds005178)، نسخهٔ متادیتا a57deb78cf1294497db88d73aaed06813850f236. کدهای قبلی و Ostad تغییر نکرده‌اند.\n'
    (OUT/'COMPARISON_FA.md').write_text(text,encoding='utf-8');print('Comparison written; nested20',complete,'EESM23',eesm_complete,flush=True)
if __name__=='__main__':
    main()
    try:
        import validation_study
        validation_study.refresh()
    except Exception:
        import traceback
        (OUT/'validation_issue.log').write_text(traceback.format_exc(),encoding='utf-8')
        traceback.print_exc()

