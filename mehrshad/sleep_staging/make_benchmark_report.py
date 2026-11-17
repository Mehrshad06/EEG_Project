from pathlib import Path
import json,shutil,hashlib,zipfile,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
import sleep_pipeline as p
BASE=p.WORK/'runs/comprehensive_20261115';TEST=BASE/'retrospective_test'
SCREEN=p.WORK/'runs/comprehensive_screen_20261115';ROB=p.WORK/'runs/comprehensive_robustness_20261115'
OUT=p.WORK/'benchmark_report';OUT.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def main():
    assert read(TEST/'complete.json')['models']>=17
    full=read(BASE/'comparison.json');screen=read(SCREEN/'comparison.json');results=read(TEST/'comparison.json');rob=read(ROB/'comparison.json')
    winner=max(full,key=lambda r:r['validation']['macro_f1']);chosen=results[winner['name']];freeze=read(TEST/'frozen_protocol.json')
    kinds=['tiny_code','deep_adapted','seq2seq_adapted','spectral_gru','ours','iit_adapted']
    fig,axes=plt.subplots(3,2,figsize=(12,11),sharey=True)
    for kind,ax in zip(kinds,axes.flat):
        for alpha in [False,True]:
            name=kind+('_alpha' if alpha else '_noalpha');h=read(BASE/name/'history.json')
            ax.plot([x['epoch'] for x in h],[x['validation']['macro_f1'] for x in h],label='Explicit alpha' if alpha else 'No explicit alpha')
        ax.set(title=kind,xlabel='Epoch',ylabel='Validation macro F1',ylim=(0,1));ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Full-data development runs — not original paper reproductions');fig.tight_layout();fig.savefig(OUT/'learning_curves.png',dpi=150);plt.close(fig)
    names=list(results);f1=[100*results[n]['pooled']['macro_f1'] for n in names];n1=[100*results[n]['pooled']['per_stage_f1'][1] for n in names]
    fig,axes=plt.subplots(1,2,figsize=(14,10),sharey=True)
    for ax,values,title in zip(axes,[f1,n1],['Macro F1','N1 F1']):
        ax.barh(np.arange(len(names)),values);ax.set_yticks(np.arange(len(names)),names,fontsize=8);ax.invert_yaxis();ax.set(xlim=(0,100),xlabel='Percent',title=title);ax.grid(axis='x',alpha=.2)
    fig.suptitle('Retrospective common holdout — previously exposed test, seed 42');fig.tight_layout();fig.savefig(OUT/'retrospective_comparison.png',dpi=150);plt.close(fig)
    text='# مقایسهٔ جامع مدل‌ها و ویژگی‌های آلفا\n\n'
    text+='این گزارش شامل غربالگری، اجرای کل داده، تکرار seed و مقایسهٔ توصیفی روی holdout مشترک است. هدف، مقایسهٔ پیاده‌سازی‌های محلی در شرایط کنترل‌شده است؛ بازتولید دقیق نتیجهٔ مقالهٔ TinySleepNet نیست.\n\n'
    text+='## پاسخ اصلی\n\n'
    text+=f"مدل انتخاب‌شده صرفاً با اعتبارسنجی: **{winner['name']}**. Macro-F1 اعتبارسنجی آن **{100*winner['validation']['macro_f1']:.2f}%** و Macro-F1 آزمون مشترک آن **{100*chosen['pooled']['macro_f1']:.2f}%** است. انتخاب مدل از روی آزمون انجام نشده است.\n\n"
    text+='در نام اجراها، noalpha یعنی «بدون ویژگی اضافی و صریح آلفا». EEG خام همچنان باند آلفا دارد. آزمایش ما اثر افزودن log توان ۸–۱۲ هرتز، log توان نسبی و log نسبت آلفا به تتا را می‌سنجد. دادهٔ EOEC استاد انگیزهٔ انتخاب این ویژگی‌هاست؛ به علت نبود برچسب خواب و مشخصات قطعی دستگاه، برچسب چشم‌بسته را خواب فرض نکردیم و دادهٔ استاد را وارد آموزش sleep نکردیم.\n\n'
    text+='## تقسیم و بودجه\n\n'
    text+='تقسیم ثابت در سطح افراد: ۶۴ آموزش، ۱۶ اعتبارسنجی و ۲۰ آزمون، با تمام شب‌های هر فرد در همان بخش. به‌ترتیب ۱۲۵، ۳۲ و ۴۰ ثبت. ۸۰٪ برای توسعه و۲۰٪ برای آزمون؛ همهٔ آمار استانداردسازی و انتقال‌ها فقط از آموزش محاسبه شدند.\n\n'
    text+='غربالگری: ۳۰۷۲ توالی تصادفی در هر دور، حداکثر۱۲ دور و patience۴. مرحلهٔ کامل: همهٔ توالی‌های آموزش، حداکثر۴۰ دور و patience۸. توقف زودهنگام ممکن است دورهای واقعی را کمتر کند. این بودجه با۲۰۰ دور و cross-validation مقاله یکسان نیست. مسیر ResNet از batch۶۴ و بقیه از۱۶ استفاده کرده‌اند؛ تعداد updateها در هر دور برابر نیست.\n\n'
    text+='## مقایسهٔ مرحلهٔ کامل روی اعتبارسنجی\n\n'
    text+=table(['خانوادهٔ محلی','بدون ویژگی اضافی آلفا','با آلفا','اختلاف، واحد درصد'],[[k,f"{100*next(r for r in full if r['kind']==k and not r['alpha'])['validation']['macro_f1']:.2f}",f"{100*next(r for r in full if r['kind']==k and r['alpha'])['validation']['macro_f1']:.2f}",f"{100*(next(r for r in full if r['kind']==k and r['alpha'])['validation']['macro_f1']-next(r for r in full if r['kind']==k and not r['alpha'])['validation']['macro_f1']):+.2f}"] for k in kinds])
    text+='\n## مقایسهٔ توصیفی روی آزمون مشترک\n\n'
    text+='آزمون۲۰فرد قبلاً در مرحلهٔ پیشین پروژه دیده شده بود. در این مرحله، checkpointها و ensemble پیش از خواندن دوبارهٔ آن ثابت شدند؛ نتایج آن برای تغییر مدل استفاده نشد. این آزمون تازه نیست و نتیجه نیازمند تأیید روی دادهٔ جدید یا nested CV است. جدول یک seed دارد.\n\n'
    text+=table(['مدل محلی','Accuracy٪','Macro-F1٪','Kappa','N1 F1٪'],[[n,f"{100*r['pooled']['accuracy']:.2f}",f"{100*r['pooled']['macro_f1']:.2f}",f"{r['pooled']['kappa']:.3f}",f"{100*r['pooled']['per_stage_f1'][1]:.2f}"] for n,r in results.items()])
    text+='\nEnsemble میانگین احتمال سه خانوادهٔ متمایز با بهترین اعتبارسنجی است؛ اعضا قبل از آزمون ثابت شدند: '+', '.join(freeze['ensemble']['members'])+'. انتخاب آن از روی نتیجهٔ آزمون انجام نشده است.\n\n'
    text+='## تکرار seed در بخش توسعه\n\n'
    groups=collections.defaultdict(list)
    for r in rob:groups[(r['kind'],r['alpha'])].append(r['validation']['macro_f1'])
    text+=table(['خانواده','آلفای اضافی','تعداد seed','میانگین Macro-F1٪','انحراف معیار، واحد درصد'],[[k,str(a),len(v),f'{100*np.mean(v):.2f}',f'{100*np.std(v,ddof=1):.2f}'] for (k,a),v in groups.items()])
    text+='\nسه seed روی همان تقسیم افراد، عدم‌قطعیت ناشی از تصادف آموزش را نشان می‌دهد؛ جایگزین تکرار روی افراد و مجموعه‌های مستقل نیست. مقایسهٔ alpha در یک seed را نتیجهٔ قطعی ندانید.\n\n'
    text+='## تفاوت با مدل‌های اصلی مقاله\n\n'
    text+='Tiny محلی از topology کد منتشرشده و peephole LSTM استفاده می‌کند؛ آماده‌سازی، طول توالی، optimizer، augmentation و بودجه با اصل متفاوت‌اند. Deep و seq2seq بازپیاده‌سازی سازگار‌شده‌اند، با تفاوت در pretraining، decoder و جزئیات recurrent. مسیر IIT extractor رسمی MIT را استفاده می‌کند ولی روش خروجی و توالی با اصل فرق دارد. spectral_gru فقط الهام‌گرفته از ساختار سلسله‌مراتبی SeqSleepNet و از صفر است؛ **SeqSleepNet+ (FT) اصلی اجرا نشده است**. وزن‌های انتقال یادگیری در مخزن رسمی وجود دارند، اما مسیر MATLAB/TensorFlow قدیمی آن در این benchmark بازتولید نشده است.\n\n'
    text+='همچنین decoder در غربالگری نسخهٔ۱ بدون teacher forcing بود؛ مرحلهٔ کامل نسخهٔ۲، teacher forcing فقط در train و مقداردهی اولیه از encoder دارد. ارزیابی همیشه خودرگرسیو است. تغییر نتیجهٔ این خانواده بین دو مرحله، فقط اثر بودجه نیست.\n\n'
    text+='مدل‌های دوطرفه و encoder–decoder از آیندهٔ توالی استفاده می‌کنند؛ هموارسازی Viterbi هم آفلاین است. این‌ها را از نظر زمان پاسخ با مدل یک‌طرفهٔ Tiny و مدل خودمان برابر ندانید. ویژگی‌های غنی کلاسیک و Viterbi طراحی محلی‌اند و بازتولید RF/HMM مقالهٔ دیگری نیستند. خروجی Viterbi برچسبِ رمزگشایی‌شده است، نه احتمال کالیبره‌شده.\n\n'
    text+='## اعداد نقل‌شده از مقاله، نه اجرای ما\n\n'
    paper=read(BASE/'paper_reference.json');text+=table(['روش، Sleep-EDF-v1','Accuracy٪','Macro-F1٪','Kappa'],[[n,v['accuracy'],v['macro_f1'],v['kappa']] for n,v in paper['results']['Sleep-EDF-v1'].items()])
    text+='\nاین جدول روی SC۲۰ با cross-validation است؛ benchmark محلی روی SC+ST با holdout است. بالاتر یا پایین‌تر بودن یک عدد به‌تنهایی اثبات برتری بر نسخهٔ اصلی نیست. برای ادعای مقاله‌ای باید داده، افراد، برش بیداری، scoring، آموزش و پروتکل ارزیابی همسان شوند.\n\n'
    text+='## محدودیت و فایل‌ها\n\n'
    text+='تفاوت batch، بودجهٔ محدود، انتخاب بهترین دور روی اعتبارسنجی، seed محدود، آماده‌سازی مشترک z-score و تفاوت پیاده‌سازی‌ها می‌تواند رتبه‌بندی را تغییر دهد. برش خواب با برچسب مرجع، پروتکل retrospective است. نتیجه مربوط به EEG روی سر است و عملکرد روی گوش یا تشخیص قطعی چشم را اثبات نمی‌کند. برای جزئیات هر نسخه BENCHMARK_SCOPE_FA.md و card.json هر اجرا را ببینید.\n\n'
    text+='منبع: Books/10.1109_embc44109.2020.9176741_w7u2.pdf، جدولII صفحه۴. کدها و مجوزها و commit مرجع در paper_reference.json ثبت شده‌اند. فایل‌های استاد فقط خوانده شده‌اند. وزن‌ها و تاریخچه‌های بزرگ در runs می‌مانند؛ بستهٔ گزارش، کد و نتایج جمع‌وجور را دارد.\n\n'
    text+='![روند آموزش](learning_curves.png)\n\n![مقایسهٔ توصیفی holdout](retrospective_comparison.png)\n'
    (OUT/'REPORT_FA.md').write_text(text,encoding='utf-8')
    for path in [BASE/'comparison.json',SCREEN/'comparison.json',ROB/'comparison.json',TEST/'comparison.json',TEST/'paired_alpha_deltas.json',TEST/'frozen_protocol.json',BASE/'paper_reference.json',BASE/'environment.json']:
        name=('screening' if path.parent==SCREEN else 'robustness' if path.parent==ROB else 'retrospective' if path.parent==TEST else 'full')+'_'+path.name
        shutil.copy2(path,OUT/name)
    print('Report and figures written',OUT)
if __name__=='__main__':main()
