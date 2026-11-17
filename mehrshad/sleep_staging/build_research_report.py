from pathlib import Path
import json,csv,shutil,hashlib,zipfile,sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
import sleep_pipeline as p
BASE=p.WORK/'runs/comprehensive_20261115';EXT=p.WORK/'runs/research_extension_20261116';FEAT=p.WORK/'runs/feature_research_20261116';FUS=p.WORK/'runs/fusion_research_20261116';ROB=p.WORK/'runs/comprehensive_robustness_20261115'
OUT=p.WORK/'research_report_20261116';OUT.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def percent(x):return '—' if x is None else f'{100*x:.2f}'
def main():
    assert (EXT/'complete.json').exists()
    assert (ROB/'complete.json').exists(),'Seed repetitions must finish before publishing report'
    original=read(BASE/'retrospective_test/comparison.json');classical=read(EXT/'classical_test.json');fusion=read(EXT/'fusion_test.json');post=read(EXT/'temporal_test.json');freeze=read(EXT/'frozen_protocol.json');alltest={**original,**classical,**fusion}
    for name,result in post.items():alltest[freeze['selected_base']+'__'+name]=result
    validation={r['name']:r for path in [BASE/'comparison.json',BASE/'classical_comparison.json',BASE/'rich_classical/comparison.json',FEAT/'comparison.json',FUS/'comparison.json'] for r in read(path)}
    # Older classical development file reused a short method name for both alpha
    # settings; frozen evaluator metadata has canonical unique names.
    for row in read(BASE/'retrospective_test/frozen_protocol.json')['classical']:validation[row['name']]=row
    if (BASE/'retrospective_test/ensemble_validation.json').exists():validation['Ensemble_top3_validation']=dict(validation=read(BASE/'retrospective_test/ensemble_validation.json')['validation'])
    for name,r in post.items():
        config=r['config'];row=next(v for v in freeze['temporal_candidates'] if v['config']==config);validation[freeze['selected_base']+'__'+name]=row
    raw_state=torch.load(BASE/'ours_alpha/best.pt',map_location='cpu',weights_only=False)['model'];spec_state=torch.load(BASE/'spectral_gru_alpha/best.pt',map_location='cpu',weights_only=False)['model']
    frozen_count=sum(v.numel() for k,v in raw_state.items() if k.startswith('own.cnn.'))+sum(v.numel() for k,v in spec_state.items() if k.startswith('frame.') or k.startswith('att.'))
    budgets={name:dict(trainable=read(FUS/name/'card.json')['parameters'],frozen=frozen_count) for name in fusion}
    rows=[]
    for name,result in alltest.items():
        m=result['pooled'];v=validation.get(name,{});per=np.array([r['macro_f1'] for r in result['per_subject'].values()])
        rows.append(dict(name=name,validation_macro_f1=v.get('validation',{}).get('macro_f1'),test_accuracy=m['accuracy'],test_macro_f1=m['macro_f1'],test_kappa=m['kappa'],W_f1=m['per_stage_f1'][0],N1_f1=m['per_stage_f1'][1],N2_f1=m['per_stage_f1'][2],N3_f1=m['per_stage_f1'][3],REM_f1=m['per_stage_f1'][4],subject_mean_macro_f1=float(per.mean()),SC_macro_f1=result['per_cohort']['SC']['macro_f1'],ST_macro_f1=result['per_cohort']['ST']['macro_f1'],epochs=m['epochs'],subjects=len(result['per_subject']),features=v.get('features'),parameters=v.get('parameters'),training_seconds=v.get('training_seconds',v.get('seconds')),test_is_fresh=False))
        budget=budgets.get(name);rows[-1]['trainable_parameters']=budget['trainable'] if budget else v.get('parameters');rows[-1]['frozen_encoder_parameters']=budget['frozen'] if budget else 0
        if budget:rows[-1]['parameters']=budget['trainable']+budget['frozen']
        rows[-1]['training_scope']='head_only_frozen_embeddings' if budget else 'end_to_end_neural' if name in {r['name'] for r in read(BASE/'comparison.json')} else 'classifier_after_feature_extraction' if name in classical else 'see_source_protocol'
    with (OUT/'all_results.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'all_results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'all_subject_metrics.json').write_text(json.dumps(alltest,ensure_ascii=False,indent=2),encoding='utf-8')
    title='# مقایسهٔ جامع مدل‌های مرحله‌بندی خواب\n\n'
    text=title+'تاریخ: ۲۰۲۶-۱۱-۱۶. نتیجهٔ اجراهای واقعی محلی؛ عدد مقاله یا Kaggle به‌عنوان نتیجهٔ اجرای ما وارد جدول نشده است.\n\n'
    chosen=alltest[freeze['selected_base']]['pooled'];old=original['ours_alpha']['pooled'];selected_intervals=read(EXT/'selected_model_intervals.json')
    text+=f"مدل انتخاب‌شده فقط بر اساس اعتبارسنجی، **{freeze['selected_base']}**، روی holdout ثابت به accuracy={100*chosen['accuracy']:.2f}% و macro-F1={100*chosen['macro_f1']:.2f}% رسید؛ تغییر تجمیعی MF1 نسبت به مدل قبلی خودمان {100*(chosen['macro_f1']-old['macro_f1']):+.2f} واحد درصد است. فاصلهٔ توصیفی اختلاف میانگین فردی نسبت به مدل قبلی شامل صفر است؛ بنابراین بهبود قطعی جمعیتی اثبات نشده است.\n\n"
    text+='## پروتکل و حدود نتیجه\n\n'
    text+='Fpz-Cz تک‌کاناله، ۱۰۰ هرتز، اپک ۳۰ثانیه‌ای؛ W/N1/N2/N3/REM. تقسیم بر مبنای فرد: ۶۴ آموزش، ۱۶ اعتبارسنجی و ۲۰ آزمون؛ همهٔ شب‌های هر فرد در یک بخش. نسبت توسعه/آزمون ۸۰/۲۰ است. استانداردسازی، انتخاب ویژگی و ماتریس انتقال فقط روی آموزش fit شدند. انتخاب checkpoint و تنظیمات اصلاح زمانی روی اعتبارسنجی است.\n\n'
    text+='**آزمون بازنگرانه است:** همین holdout در مرحلهٔ پیشین پروژه دیده شده بود؛ با وجود فریز تمام وزن‌ها و تنظیمات پیش از این ارزیابی، آزمون مستقل تازه محسوب نمی‌شود. جدول، شواهد توصیفی روی افراد ثابت است؛ تنظیم مجدد روی آن انجام نشده است. مقایسه با EDF20/78 مقالات به‌علت ترکیب SC+ST و پروتکل متفاوت، ادعای برتری بر مقاله نیست.\n\n'
    text+=f"{len(original)} نسخه در benchmark اصلی، {len(classical)} ترکیب ویژگی/انتخاب/طبقه‌بند، {len(fusion)} مدل ترکیبی تازه و {len(post)} خروجی خام/اصلاح‌شدهٔ یک پایه بررسی شدند. ردیف خام پایه در جدول اصلاحات تکرار عمدی برای مقایسهٔ جفت‌شده است؛ این تعداد به معنی همهٔ معماری‌های مستقل نیست.\n\n"
    text+='بستن چشم معادل خواب نیست. دادهٔ استاد برای بررسی آلفا بود و به آن برچسب ساختگی مراحل خواب ندادیم. نتایج فعلی روی EEG پوست سر است؛ عملکرد داخل‌گوش هنوز ارزیابی نشده است. فایل‌های Ostad تغییر نکردند.\n\n'
    text+='## مدل‌های عمیق و مقایسه‌کننده‌های اصلی\n\n'
    headers=['مدل','Val MF1%','Test Acc%','Test MF1%','Kappa','N1 F1%','میانگین فردی MF1%']
    def formatted(row):return [row['name'],percent(row['validation_macro_f1']),percent(row['test_accuracy']),percent(row['test_macro_f1']),f"{row['test_kappa']:.3f}",percent(row['N1_f1']),percent(row['subject_mean_macro_f1'])]
    text+=table(headers,[formatted(r) for r in rows if r['name'] in original or r['name'] in fusion])
    text+='\nمقایسهٔ جفت‌شدهٔ مدل‌های فریز‌شده؛ هدف، سنجش توصیفی تفاوت است و از این اعداد برای انتخاب یا تنظیم تازه استفاده نشده است:\n\n'
    text+=table(['مقایسه','تغییر MF1 تجمیعی (واحد درصد)','تغییر MF1 فردی','CI95 توصیفی فردی'],[[name,f"{100*r['pooled_delta']:+.2f}",f"{100*r['subject_mean_delta']:+.2f}",f"[{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}]"] for name,r in selected_intervals.items()])+'\n'
    text+='\nپارامترهای فعال مدل‌های ترکیبی (فقط بخش‌های واقعاً مصرف‌شدهٔ دو encoder؛ LSTM و headهای قدیمی در محاسبه استفاده نمی‌شوند):\n\n'
    text+=table(['مدل','head قابل آموزش','encoder فریز','مجموع فعال'],[[name,b['trainable'],b['frozen'],b['trainable']+b['frozen']] for name,b in budgets.items()])+'\n'
    text+='\nمدل‌های tiny/deep/iit/seq2seq/spectral اقتباس‌های ثبت‌شده‌اند و بازتولید دقیق مقاله نیستند؛ جزئیات تفاوت‌ها در BENCHMARK_SCOPE_FA.md است. مدل‌های ترکیبی تازه دو encoder فریز‌شدهٔ raw/spectral را به‌اضافهٔ ۵۵ ویژگی می‌گیرند. تعداد پارامتر head هزینهٔ کل سیستم نیست؛ دو encoder هم در استنتاج لازم‌اند. GRU زمینهٔ ۲۰ اپک و Transformer زمینهٔ ۴۰ اپک دارد؛ این تفاوت هم‌زمان اجازهٔ نسبت دادن سود صرفاً به attention را نمی‌دهد. نسخهٔ boundary_gru20 یک سر کمکی تشخیص تغییر مرحله با وزن loss ثابت ۰٫۱ دارد؛ هدف کمکی فقط از برچسب آموزش ساخته می‌شود و هنگام استنتاج برچسب قبلی یا بعدی دریافت نمی‌کند. این آزمایش مستقل است و ادعای نوآوری ادبیات یا سود قطعی ندارد.\n\n'
    reference=read(BASE/'paper_reference.json');published=[]
    for cohort,models in reference['results'].items():
        for name,m in models.items():published.append([cohort,name,f"{m['accuracy']:.1f}",f"{m['macro_f1']:.1f}",f"{m['kappa']:.2f}"])
    text+='## اعداد منتشرشدهٔ مقاله؛ جدا از اجرای ما\n\n'
    text+='جدول II صفحهٔ ۴ TinySleepNet، DOI: 10.1109/EMBC44109.2020.9176741. این ردیف‌ها از مقاله نقل عددی شده‌اند؛ داده و تقسیم و روش آموزش آن‌ها با اجرای ما برابر نیست. ستون delta یا ادعای شکست مقاله از تفاضل این جدول با جدول محلی ساخته نمی‌شود.\n\n'
    text+=table(['دادهٔ مقاله','مدل مقاله','Accuracy%','Macro-F1%','Kappa'],published)+'\n'
    text+='## ارزش افزودهٔ ویژگی‌ها و انتخاب ویژگی\n\n'
    text+='پایه ۲۶ ویژگی زمانی/طیفی و آلفا؛ موجک ۲۴ ویژگی db4 سطح۵؛ پیچیدگی ۵ ویژگی AntroPy روی سیگنال با downsample ضد alias به ۲۵هرتز. در نتیجه تغییر پیچیدگی در مقیاس زمانی ۲۵هرتز سنجیده شده، نه ۱۰۰هرتز. PyWavelets و Boruta در optional_deps پروژه نصب شده‌اند.\n\n'
    text+='mRMR از تفاضل MI با هدف و متوسط MI با ویژگی‌های منتخب، با حداکثر ۸ bin کوانتایلی آموزش و حداکثر ۲۰ ویژگی استفاده می‌کند. Boruta تا ۲۵ تکرار با forest صددرختی و فقط ویژگی تأییدشده اجرا شد. برای انتخاب ویژگی یک نمونهٔ stratified بیست‌هزاراپکی صرفاً از آموزش استفاده شد. Boruta در این بودجه تمام ویژگی‌های هر گروه را تأیید کرد؛ به همین دلیل ردیف‌های آن با بدون انتخاب برابرند. این ۳۶ ترکیب، ۳۶ مدل متمایز از نظر وزن نیستند. SVM این جدول **LinearSVC** است؛ آزمون کرنل RBF ادعا نمی‌شود. پارامترهای طبقه‌بندها ثابت‌اند؛ این sweep توسعه است و nested CV نیست.\n\n'
    text+=table(headers,[formatted(r) for r in rows if r['name'] in classical])
    text+='\n![اثر گروه ویژگی](feature_ablation.png)\n\n'
    text+='## اصلاح یک مدل پایهٔ یکسان\n\n'
    text+=f"پایهٔ انتخاب‌شده فقط بر مبنای macro-F1 اعتبارسنجی: **{freeze['selected_base']}**. خروجی خام این پایه حفظ شده است. HMM از شمارش انتقال برچسب آموزش با add-one smoothing و Viterbi استفاده می‌کند. انتشار از log احتمال شبکه با اصلاح prior و وزن انتقالِ منتخب روی اعتبارسنجی به دست می‌آید؛ این یک hybrid NN-HMM با likelihood تقریبی است، نه مدل generative کالیبره‌شده.\n\n"
    text+='هموارسازی ساده، میانگین احتمال همسایه‌هاست و HMM ندارد. نسخهٔ entropy blend به اپک‌های کم‌اطمینان وزن همسایهٔ بیشتری می‌دهد؛ این ایدهٔ آزمایشی تضمین‌شده نیست. HMM و میانگین دوطرفه آفلاین‌اند. causal_mean تنها برای اصلاح از گذشته استفاده می‌کند؛ اگر پایه آینده را ببیند، کل سیستم همچنان علّی نیست. هیچ اصلاحی از مرز شب یا فاصلهٔ نامعتبر عبور نمی‌کند.\n\n'
    text+=table(headers,[formatted(r) for r in rows if '__base_' in r['name']])
    intervals=read(EXT/'temporal_intervals.json');text+='\nتغییر MF1 به‌صورت میانگین اختلاف هر فرد و بازنمونه‌گیری ۱۰هزاربارهٔ افراد؛ فاصله‌ها توصیفی، تعدیل‌نشده و روی holdout بازاستفاده‌شده‌اند:\n\n'
    text+=table(['اصلاح','تغییر MF1 فردی (واحد درصد)','CI95 توصیفی'],[[name,f"{100*r['subject_mean_delta']:+.2f}",f"[{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}]"] for name,r in intervals.items()])
    text+='\n![اصلاحات روی یک پایه](temporal_comparison.png)\n\n'
    text+='نمونهٔ زیر اولین ثبت آزمون در ترتیب ثابت افراد است؛ بر مبنای خوب بودن نتیجه انتخاب نشده. محور زمان از اولین اپک معتبرِ بخش نگه‌داشته‌شده شروع می‌شود. فاصله‌های نامعتبر خالی مانده‌اند.\n\n![نمونهٔ مرحله‌بندی](example_hypnogram.png)\n\n'
    text+='## پایداری seed و آلفا\n\n'
    alpha_delta=read(BASE/'retrospective_test/paired_alpha_deltas.json')
    text+='اثر افزودن سه ویژگی صریح آلفا در خانواده‌های اصلی؛ اختلاف‌ها نسبت به نسخهٔ بدون ویژگی صریح آلفا هستند و به معنی حذف باند آلفا از EEG خام نیستند:\n\n'
    text+=table(['خانواده','تغییر MF1 تجمیعی (واحد درصد)','تغییر MF1 فردی','CI95 توصیفی فردی'],[[name,f"{100*r['pooled_macro_f1_delta']:+.2f}",f"{100*r['subject_mean_delta']:+.2f}",f"[{100*r['subject_bootstrap95'][0]:+.2f}, {100*r['subject_bootstrap95'][1]:+.2f}]"] for name,r in alpha_delta.items()])+'\n'
    robust=read(ROB/'comparison.json');pairs=[]
    for kind in sorted({r['kind'] for r in robust}):
        for alpha in [False,True]:
            rr=[r for r in robust if r['kind']==kind and r['alpha']==alpha];vals=np.array([r['validation']['macro_f1'] for r in rr]);pairs.append([kind,alpha,','.join(str(r['seed']) for r in rr),f'{100*vals.mean():.2f}',f'{100*vals.std(ddof=1):.2f}'])
    text+=table(['خانواده','آلفا','seed','میانگین Val MF1%','SD (واحد درصد)'],pairs)
    text+='\nاین تکرارها تغییرپذیری بهینه‌سازی روی همان تقسیم‌اند، نه تکرار مستقل جمعیت. وجود سه ویژگی آلفا به معنی قطعیت خواب یا سود همگانی نیست. در ablation مدل ترکیبی فقط سه ویژگی صریح آلفا صفر می‌شوند؛ نمایش خام، طیفی و موجک همچنان اطلاعات همین باند را دارند.\n\n'
    if (FUS/'head_stability.json').exists():
        heads=read(FUS/'head_stability.json');vals=np.array([r['validation']['macro_f1'] for r in heads]);text+=f"تکرار بخش جدید مدل {heads[0]['name']} با seedهای ۴۲، ۴۳ و ۴۴، در حالی که دو encoder همگی ثابت و متعلق به seed۴۲ هستند: Val MF1 = {100*vals.mean():.2f} ± {100*vals.std(ddof=1):.2f} واحد درصد. این صرفاً پایداری head تحت encoder ثابت است و تکرار کل سیستم محسوب نمی‌شود.\n\n"
    screen=read(p.WORK/'runs/comprehensive_screen_20261115/comparison.json');fullrows=read(BASE/'comparison.json');fullmap={r['name']:r for r in fullrows}
    text+='## غربالگری محدود در برابر آموزش کامل\n\n'
    text+='اعداد این بخش فقط اعتبارسنجی‌اند. غربالگری حداکثر ۱۲ دور و ۳۰۷۲ توالی آموزش در هر دور دارد؛ اجرای کامل تمام آموزش و حداکثر ۴۰ دور را مصرف می‌کند. نسخهٔ seq2seq در غربالگری بدون teacher forcing و در اجرای کامل با teacher forcing صرفاً آموزش است؛ اختلاف آن را اثر خالص بودجه ندانید.\n\n'
    text+=table(['نسخه','Screen Val MF1%','Full Val MF1%','دور کامل'],[[r['name'],percent(r['validation']['macro_f1']),percent(fullmap[r['name']]['validation']['macro_f1']),fullmap[r['name']]['epochs']] for r in screen])+'\n'
    with (OUT/'screening_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['name','screen_validation_macro_f1','full_validation_macro_f1','full_epochs']);w.writerows([[r['name'],r['validation']['macro_f1'],fullmap[r['name']]['validation']['macro_f1'],fullmap[r['name']]['epochs']] for r in screen])
    kaggle=read(p.WORK/'runs/kaggle_inspired_validation/comparison.json');text+='## آزمایش مستقل الهام‌گرفته از Kaggle\n\n'
    text+='این سه ردیف فقط اعتبارسنجی‌اند و در جدول ۶۶ردیفی آزمون ادغام نشده‌اند. روش ۱۵ویژگی و GMM قطری، بازتولید دقیق نوت‌بوک‌های نویسندگان نیست. ممیزی نشت و هم‌ترازی هر چهار نوت‌بوک در KAGGLE_REVIEW_FA.md آمده است.\n\n'
    text+=table(['روش','Val Accuracy%','Val Macro-F1%'],[[r['name'],percent(r['validation']['accuracy']),percent(r['validation']['macro_f1'])] for r in kaggle['results']])+'\n'
    (OUT/'kaggle_validation_comparison.json').write_text(json.dumps(kaggle,indent=2),encoding='utf-8')
    confidence=read(EXT/'confidence.json');text+='## اطمینان و پوشش\n\n'
    text+=f"ECE ده‌بخشی خروجی خام پایه: {confidence['ECE10']:.4f}؛ NLL: {confidence['NLL']:.4f}. با آستانهٔ confidence که صرفاً از اعتبارسنجی تعیین شده، پوشش آزمون {100*confidence['retained_coverage']:.2f}% و accuracy بخش باقی‌مانده {100*confidence['retained']['accuracy']:.2f}% است. **این عدد با دقت در پوشش ۱۰۰٪ قابل رقابت نیست** و به‌عنوان بهبود اصلی گزارش نمی‌شود.\n\n"
    text+='## منابع جدید و مسیر بازتولید\n\n'
    text+='P17: [Memory/transition,2025](https://doi.org/10.3390/brainsci15080789). P18: [SleepLT,2026](https://doi.org/10.3390/app16094092). P19: [Physiology/confidence,2026](https://doi.org/10.3389/frsip.2026.1956948). P20: [DistillSleep,2025](https://doi.org/10.1093/sleep/zsaf240). منابع و خلاصه‌های کم‌توکن در Books ذخیره شدند؛ مدل‌های جدید ما بازتولید این مقالات نیستند.\n\n'
    text+='کد: run_comprehensive.py → run_robustness.py؛ feature_research.py؛ fusion_research.py؛ extended_evaluation.py؛ build_research_report.py. فایل all_results.csv شامل F1 پنج مرحله، تفکیک SC/ST و میانگین فردی است. frozen_protocol.json تنظیمات انتخاب‌شده پیش از آزمون را ثبت می‌کند. cache و checkpointهای بزرگ در پروژه می‌مانند. جدول‌های غربالگری و اجرای کامل جدا هستند؛ نسخهٔ seq2seq آن‌ها تفاوت ثبت‌شده دارد.\n'
    (OUT/'REPORT_FA.md').write_text(text,encoding='utf-8')
    # Feature ablation plots isolate feature addition only within each same classifier.
    dev=read(FEAT/'comparison.json');fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,method in zip(axes,['RandomForest','XGBoost','LinearSVM']):
        vals=[next(r['validation']['macro_f1'] for r in dev if r['group']==group and r['selection']=='none' and r['method']==method)*100 for group in ['base','base_wavelet','base_nonlinear','all']];bars=ax.bar(['Base','+Wavelet','+Nonlinear','+Both'],vals,color=['#8fa0b0','#528ab3','#62a08e','#b38c57']);ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8);ax.set_title(method);ax.tick_params(axis='x',rotation=25);ax.set_ylim(0,85)
    axes[0].set_ylabel('Validation macro-F1 (%)');fig.suptitle('Feature additions; same model, no feature selection');fig.tight_layout();fig.savefig(OUT/'feature_ablation.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));names=list(post);values=[post[n]['pooled']['macro_f1']*100 for n in names];bars=ax.bar(names,values,color='#4c8dba');ax.bar_label(bars,fmt='%.2f',padding=3);ax.set_ylim(0,100);ax.set_ylabel('Retrospective holdout macro-F1 (%)');ax.tick_params(axis='x',rotation=20);fig.tight_layout();fig.savefig(OUT/'temporal_comparison.png',dpi=160);plt.close(fig)
    split=read(p.WORK/'subject_split.json');first_subject=sorted({r['subject'] for r in split['test']})[0];record=next(r for r in split['test'] if r['subject']==first_subject);stem=Path(record['path']).stem;folder=p.CACHE/stem;y=np.load(folder/'y.npy');ids=np.load(folder/'epoch.npy');valid=y>=0;y=y[valid];ids=ids[valid];span=np.arange(ids[0],ids[-1]+1);times=(span-span[0])/120;stagepos=np.array([4,2,1,0,3]);fig,axes=plt.subplots(4,1,figsize=(12,7),sharex=True)
    example=[('Reference',y)]+[(name,np.load(EXT/(name+'.npz'))['prob'][:len(y)].argmax(1)) for name in ['base_raw','base_HMM','base_mean']]
    for ax,(name,pred) in zip(axes,example):
        line=np.full(len(span),np.nan);line[ids-ids[0]]=stagepos[pred];ax.step(times,line,where='post',linewidth=.8);ax.set_yticks(range(5),['N3','N2','N1','REM','W']);ax.set_ylabel(name);ax.grid(alpha=.2)
    axes[0].set_title(stem+' — first prespecified test record, not selected by score');axes[-1].set_xlabel('Hours from first retained epoch');fig.tight_layout();fig.savefig(OUT/'example_hypnogram.png',dpi=160);plt.close(fig)
    # Model-independent completeness checks.
    epochs={r['epochs'] for r in rows};subjects={r['subjects'] for r in rows};assert len(epochs)==len(subjects)==1 and subjects=={20}
    ver=dict(rows=len(rows),same_test_epochs=epochs.pop(),same_test_subjects=20,feature_runs=len(dev),fusion_runs=len(fusion),temporal_same_base=freeze['selected_base'],test_is_fresh=False)
    (OUT/'verification.json').write_text(json.dumps(ver,indent=2),encoding='utf-8')
    cells=[nbformat.v4.new_markdown_cell('# Sleep staging: completed research comparison\n\n'+text.split('## پروتکل')[0].replace(title,'')),nbformat.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\nroot=Path.cwd()\ndf=pd.read_csv(root/'all_results.csv')\ndisplay(df)\ndisplay(Image(filename=str(root/'feature_ablation.png')))\ndisplay(Image(filename=str(root/'temporal_comparison.png')))"),nbformat.v4.new_code_cell("display(Markdown((root/'REPORT_FA.md').read_text(encoding='utf-8')))"),nbformat.v4.new_markdown_cell('Training and evaluation source files are included beside this notebook. Re-running the report only reads frozen results. Do not tune models on the reused holdout. Opening this notebook does not launch training or read EEG waveforms.')]
    nb=nbformat.v4.new_notebook(cells=cells);nb.metadata.kernelspec=dict(display_name='Python3',language='python',name='python3');nbformat.write(nb,OUT/'research_comparison.ipynb')
    sources=['feature_research.py','fusion_research.py','fusion_stability.py','extended_evaluation.py','paired_model_intervals.py','build_research_report.py','benchmark_models.py','benchmark_models_screen_v1.py','sleep_pipeline.py','run_comprehensive.py','run_robustness.py','run_robustness_parallel.py','run_screening.py','finalize_research.py','evaluate_benchmark.py','benchmark_classical.py','benchmark_rich_classical.py','kaggle_feature_baseline.py','BENCHMARK_SCOPE_FA.md','KAGGLE_REVIEW_FA.md','RESEARCH_SEQUENCE_FA.md','IMAGE_TASK_CHECKLIST_FA.md','RESEARCH_README_FA.md','research_environment.json','ostad_integrity_20261116.json']
    for name in sources:shutil.copy2(p.WORK/name,OUT/name)
    for folder,prefix,names in [(BASE,'full',['comparison.json','protocol.json','paper_reference.json','environment.json']),(ROB,'robustness',['comparison.json','plan.json','complete.json']),(FEAT,'features',['comparison.json','protocol.json','feature_dictionary.json']),(FUS,'fusion',['comparison.json','protocol.json']),(EXT,'extension',['frozen_protocol.json','temporal_test.json','temporal_intervals.json','confidence.json'])]:
        for name in names:shutil.copy2(folder/name,OUT/(prefix+'_'+name))
    shutil.copy2(EXT/'selected_model_intervals.json',OUT/'selected_model_intervals.json')
    shutil.copy2(BASE/'retrospective_test/paired_alpha_deltas.json',OUT/'paired_alpha_deltas.json')
    if (BASE/'retrospective_test/ensemble_validation.json').exists():shutil.copy2(BASE/'retrospective_test/ensemble_validation.json',OUT/'ensemble_validation.json')
    shutil.copy2(p.WORK/'ensemble_validation.py',OUT/'ensemble_validation.py')
    shutil.copytree(p.WORK/'vendor',OUT/'vendor',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    if (FUS/'head_stability.json').exists():shutil.copy2(FUS/'head_stability.json',OUT/'fusion_head_stability.json')
    notes=OUT/'recent_paper_notes';notes.mkdir(exist_ok=True)
    for ident in ['P17','P18','P19','P20']:
        for file in (p.ROOT/'Books/summaries').glob(ident+'*'):shutil.copy2(file,notes/file.name)
    print(json.dumps(ver));print('REPORT BUILT',OUT,flush=True)
if __name__=='__main__':main()
