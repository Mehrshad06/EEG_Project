"""Assemble completed project evidence without retraining or retuning models."""
from pathlib import Path
import json,csv,shutil,hashlib,sys,importlib.metadata as md
import numpy as np
import nbformat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[4];W=P/'mehrshad/research/n1_kd_20261216';O=Path(__file__).resolve().parents[1]/'reports';O.mkdir(parents=True,exist_ok=True)
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def pct(x):return f'{100*x:.2f}'
def main():
    rows=[];all_subject={}
    for run,norm in [('edf20_corrected_pilot','BN'),('edf20_gn_pilot','GN')]:
        base=W/'runs'/run;assert (base/'test_complete.json').exists();dev={r['name']:r for r in read(base/'validation_comparison.json')};test=read(base/'test_comparison.json')
        for name,score in test.items():
            val=dev[name]['best']['validation'];m=score['pooled'];rows.append(dict(normalization=norm,model=name,validation_macro_f1=val['macro_f1'],validation_N1_f1=val['per_stage_f1'][1],test_accuracy=m['accuracy'],test_macro_f1=m['macro_f1'],test_N1_f1=m['per_stage_f1'][1],test_kappa=m['kappa'],test_W_f1=m['per_stage_f1'][0],test_N2_f1=m['per_stage_f1'][2],test_N3_f1=m['per_stage_f1'][3],test_REM_f1=m['per_stage_f1'][4],epochs=dev[name]['epochs'],best_epoch=dev[name]['best']['epoch'],test_epochs=m['epochs'],test_subjects=len(score['per_subject']),test_is_fresh=False));all_subject[norm+'/'+name]=score
    assert len(rows)==10 and len({r['test_epochs'] for r in rows})==1 and {r['test_subjects'] for r in rows}=={4}
    with (O/'corrected_kd_results.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (O/'corrected_kd_results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');(O/'corrected_kd_subject_metrics.json').write_text(json.dumps(all_subject,indent=2),encoding='utf-8')
    audit=(W/'docs/AUDIT_FA.md').read_text(encoding='utf-8');(O/'AUDIT_FA.md').write_text(audit,encoding='utf-8')
    headline='# گزارش کار و نتایج اصلاح‌شده\n\n'
    text=headline+'تاریخ: ۲۰۲۶-۱۲-۱۶. مسیر جاری پروژه C:/0Me/EEG_Project است. سه فایل ارسالی بررسی و نسخهٔ اصلی محفوظ مانده است. کد اصلاح‌شده در mehrshad/research/n1_kd_20261216 قرار دارد.\n\n'
    text+='## نتیجهٔ اصلی\n\n'
    text+='اشکال قطعیِ انتخاب epoch روی همان فرد گزارش نهایی رفع شد؛ split جدید ۱۲train/۴val/۴test، همهٔ شب‌ها در سطح فرد است. هشت student و دو teacher با BatchNorm/GroupNorm و ablation دوبعدی KD و focal+contrastive آموزش دیدند. همهٔ checkpointها پیش از آزمون فریز شدند.\n\n'
    selection=read(W/'protocols/global_test_freeze.json')['selected_student_by_validation_macro_f1'];text+=f'انتخاب از پیش تعیین‌شده بر اساس MF1 اعتبارسنجی: **{selection}**. بهترین عدد مشاهده‌شده روی test، معیار انتخاب تازه نشد. این پایلوت یک split و سقف ۱۲epoch دارد؛ ۲۰fold کامل یا نتیجهٔ مستقل جدید روی جامعهٔ دیگر نیست.\n\n'
    text+=table(['Norm','مدل','Val MF1%','Val N1%','Test ACC%','Test MF1%','Test N1%','Kappa'],[[r['normalization'],r['model'],pct(r['validation_macro_f1']),pct(r['validation_N1_f1']),pct(r['test_accuracy']),pct(r['test_macro_f1']),pct(r['test_N1_f1']),f"{r['test_kappa']:.3f}"] for r in rows])
    text+='\nدر BN، KD نسبت به همان student بدون KD مفید بود؛ در GN سود یکسانی دیده نشد. loss افزودهٔ N1 نیز بهبود یکنواخت ایجاد نکرد. از این پایلوت نمی‌توان نتیجه گرفت student همیشه باید ضعیف‌تر/قوی‌تر باشد یا هر جزء به‌طور قطعی مفید است. نتیجهٔ قبلی ۶۶ردیفی روی ۲۰ فرد SC+ST با این split چهارفردی EDF20 قابل رتبه‌بندی مستقیم نیست.\n\n'
    text+='## ورود دادهٔ واقعی داخل‌گوش\n\n'
    qc=read(P/'mehrshad/data/eesm/analysis/pilot_alignment_qc.json');ir=read(P/'mehrshad/data/eesm/analysis/pilot_interrater.json');text+=f"EESM19 و EESM23 در منابع رسمی پیدا شدند؛ inventory واقعی ۸۰+۲۰ شب دارای PSG را ثبت می‌کند. یک شب EESM23 با ear-EEG و PSG دانلود و صحت بایت‌ها کنترل شد. پس از هم‌ترازی، فیلتر و QC، {qc['accepted_epochs']} اپک ۳۰ثانیه‌ای شامل {qc['stage_counts']['N1']} اپک N1 آماده است. هنوز مدل روی EESM آموزش یا ارزیابی عملکرد نشده است.\n\n"
    text+=f"در یک شب توسعه از EESM19، توافق دو نمره‌گذار {100*ir['agreement']:.2f}% و N1-F1={100*ir['per_stage_f1'][1]:.2f}% بود. سازندهٔ هدف نرم برای ۹۴۲ اپک و ۱۱۸ اختلاف آماده شد؛ این ابزار هنوز نتیجهٔ آموزش ندارد و سقف عملکرد تعیین نمی‌کند.\n\n"
    text+='![سیگنال جفت‌شده](paired_epoch.png)\n\n![طیف و مراحل مرجع](ear_psd_hypnogram.png)\n\n![توافق دو نمره‌گذار](interrater_f1.png)\n\n'
    text+='## تکمیل بند ویژگی‌های زمانی/فرکانسی\n\n'
    fd=read(W/'reports/feature_domain_validation.json');importance=read(W/'reports/feature_permutation_importance.json');text+='مقایسهٔ زمانی‌تنها، فرکانسی‌تنها و ترکیب روی همان ۶۴train/۱۶val قبلی تکمیل شد؛ هیچ test تازه‌ای در این تحلیل اجرا نشد. اهمیت تکی ویژگی‌ها با مدل XGBoost فریز‌شده، نمونهٔ ۱۰هزاراپکی اعتبارسنجی و سه تکرار permutation محاسبه شد. هم‌بستگی بین ویژگی‌ها ممکن است اهمیت را پنهان کند؛ این تحلیل توصیفی است و استنباط علّی یا CI جمعیتی نیست.\n\n'
    text+=table(['گروه','طبقه‌بند','تعداد ویژگی','Val MF1%'],[[r['group'],r['method'],r['n_features'],pct(r['validation']['macro_f1'])] for r in fd['rows']])
    text+='\n![گروه و اهمیت ویژگی](feature_domain_importance.png)\n\n'
    text+='## کارهای باقی‌مانده و ترتیب پیشنهادی\n\n'
    text+='۱. اجرای کامل nested20fold با validation داخلی؛ طرح split ساخته و کنترل شده ولی آموزش کامل اجرا نشده است.\n\n۲. افزودن چند فرد دیگرِ EESM از بخش توسعه؛ یک فرد برای سنجش تعمیم کافی نیست. تست‌های آینده در طرح پیشنهادی رزرو شده‌اند.\n\n۳. بررسی teacher با PSG/EOG و student با ear-EEG هم‌زمان؛ montage، کیفیت کانال و تریگرها باید پیش از آموزش هر شب کنترل شوند.\n\n۴. آزمایش هدف نرمِ دو نمره‌گذار فقط در train و ارزیابی N1 همراه MF1 کلی؛ از انتخاب بر اساس test پرهیز شود.\n\n'
    text+='## کنترل‌ها و فایل‌ها\n\n'
    text+='جدایی افراد، حفظ فاصلهٔ annotation، استقلال student از EOG، ثابت‌ماندن teacher، نادیده‌گرفتن padding، finite بودن gradientها، پوشش یک‌بارهٔ افراد در طرح nested20 و SHA256 فایل‌های Ostad بررسی شدند. اطلاعات دستگاه ثبت خودمان هنوز نامشخص است. دادهٔ EOEC به برچسب خواب تبدیل نشده است. کد، گزارش، notebook، متادیتای کوچک و نتایج خلاصه برای Git آماده‌اند؛ cache، raw EESM و checkpointهای بزرگ محلی می‌مانند.\n'
    (O/'REPORT_FA.md').write_text(text,encoding='utf-8')
    for name in ['paired_epoch.png','ear_psd_hypnogram.png','interrater_f1.png']:shutil.copy2(P/'mehrshad/data/eesm/analysis'/name,O/name)
    for name in ['feature_domain_validation.json','feature_permutation_importance.json','feature_domain_importance.png']:shutil.copy2(W/'reports'/name,O/name)
    for name in ['paper_numerical_audit.json','verification.json']:shutil.copy2(W/'docs'/name,O/name)
    for name in ['dataset_inventory.json','pilot_alignment_qc.json','pilot_interrater.json','subject_split_proposed.json','scored_sessions.csv']:shutil.copy2(P/'mehrshad/data/eesm/analysis'/name,O/name)
    shutil.copy2(P/'mehrshad/data/eesm/pilot_download_manifest.json',O/'pilot_download_manifest.json');shutil.copy2(W/'protocols/global_test_freeze.json',O/'global_test_freeze.json');shutil.copy2(W/'subject_split.json',O/'corrected_subject_split.json');shutil.copy2(W/'protocols/nested20_subject_folds.json',O/'nested20_subject_folds.json')
    old=P/'mehrshad/sleep_staging/research_report_20261116';shutil.copy2(old/'all_results.csv',O/'historical_66_results.csv');shutil.copy2(old/'REPORT_FA.md',O/'HISTORICAL_REPORT_FA.md')
    for name in ['feature_ablation.png','temporal_comparison.png','example_hypnogram.png']:shutil.copy2(old/name,O/('historical_'+name))
    payload=dict(new_results=rows,selected_student=selection,eesm_qc=qc,interrater=ir,feature_domains=fd,feature_importance=importance,paper_audit=read(W/'docs/paper_numerical_audit.json'),literature=read(P/'Books/manifest.json'),historical_results=list(csv.DictReader((old/'all_results.csv').open(encoding='utf-8-sig'))),training_max_epochs=12,patience=4,cohort_history='Previously exposed SleepEDF cohort; no new independent external validation',git_remote='https://github.com/Mehrshad06/EEG_Project')
    (O/'report_payload.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(12,4));models=['teacher','student_ce','student_kd','student_focal_cl','student_kd_focal_cl'];labels=['Teacher','Student CE','Student KD','Student focal+CL','Student KD+focal+CL']
    for ax,key,title in [(axes[0],'test_macro_f1','Macro-F1'),(axes[1],'test_N1_f1','N1 F1')]:
        for j,norm in enumerate(['BN','GN']):
            vals=[next(r[key] for r in rows if r['normalization']==norm and r['model']==m)*100 for m in models];ax.bar(np.arange(5)+(j-.5)*.34,vals,width=.34,label=norm)
        ax.set_xticks(range(5),labels,rotation=25,ha='right');ax.set_ylim(0,100);ax.set_title(title);ax.legend();ax.set_ylabel('Percent')
    fig.suptitle('Corrected fixed-split pilot: 4 test subjects; no test tuning');fig.tight_layout();fig.savefig(O/'corrected_kd_comparison.png',dpi=160);plt.close(fig)
    # Scaffolded experiment notebook is filled with small read-only result cells.
    template=nbformat.read(W/'notebooks/n1_kd_review.ipynb',as_version=4)
    template.cells=[nbformat.v4.new_markdown_cell('# مرور N1، تقطیر اصلاح‌شده و پایلوت EESM\n\nاین نوت‌بوک نتایج تکمیل‌شده را می‌خواند؛ اجرای آن آموزش یا ارزیابی تازه‌ای روی آزمون راه نمی‌اندازد. PDF و AUDIT_FA.md شرح کامل روش و محدودیت‌ها را دارند.'),nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\nroot=Path.cwd()\nif not (root/'corrected_kd_results.csv').exists():\n    root=root.parent/'reports'\nassert (root/'corrected_kd_results.csv').exists(), 'Open beside the report or in project notebooks/'\ndf=pd.read_csv(root/'corrected_kd_results.csv')\ndisplay(df)\ndisplay(Image(filename=str(root/'corrected_kd_comparison.png')))"),nbformat.v4.new_markdown_cell('## EEG داخل‌گوش\n\nیک شب واقعیِ دارای PSG بررسی شده است؛ تصویر و آمار زیر نتیجهٔ آماده‌سازی داده‌اند، نه عملکرد یک مدل روی EESM.'),nbformat.v4.new_code_cell("qc=json.loads((root/'pilot_alignment_qc.json').read_text(encoding='utf-8'))\ndisplay({k:qc[k] for k in ['dataset','accepted_epochs','stage_counts','dropped','alignment']})\ndisplay(Image(filename=str(root/'paired_epoch.png')))\ndisplay(Image(filename=str(root/'ear_psd_hypnogram.png')))"),nbformat.v4.new_markdown_cell('## ویژگی‌های زمانی و فرکانسی\n\nفقط train/validation؛ اهمیت permutation به هم‌بستگی ویژگی‌ها وابسته است.'),nbformat.v4.new_code_cell("domain=json.loads((root/'feature_domain_validation.json').read_text())\ndisplay(pd.DataFrame([{'group':r['group'],'model':r['method'],'features':r['n_features'],**r['validation']} for r in domain['rows']]))\ndisplay(Image(filename=str(root/'feature_domain_importance.png')))"),nbformat.v4.new_code_cell("display(Markdown((root/'REPORT_FA.md').read_text(encoding='utf-8')))"),nbformat.v4.new_markdown_cell('## بازتولید\n\nکدهای kd_pipeline.py، train_corrected_kd.py و groupnorm_adapter.py در پوشهٔ پژوهش هستند. دادهٔ محلی و GPU لازم است. برای آموزش کامل nested20، طرح split موجود است ولی آن آزمایش هنوز اجرا نشده. نسخه‌های اصلی ارسالی در external_review/team_20261216 محفوظ‌اند.')]
    nbformat.write(template,O/'n1_kd_review.ipynb')
    print('Review payload,CSV,figures,notebook assembled',O,flush=True)
if __name__=='__main__':main()
