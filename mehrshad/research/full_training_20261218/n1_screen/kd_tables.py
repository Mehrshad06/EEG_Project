"""Build concise RTL Markdown with consistent metrics and paired comparisons."""
from pathlib import Path
import pandas as pd

out=Path(__file__).resolve().parent/'results/kd'
summary=pd.read_csv(out/'summary.csv')
delta=pd.read_csv(out/'paired.csv')
subsets=pd.read_csv(out/'subjects_and_boundaries.csv')
names={'B':'کنترل','D':'ویژگی‌های پویا','T':'دو خروجی کمکی','D+T':'پویا و دو خروجی کمکی',
       'KD_archive':'KD اصلی','KD_CPU':'بازسازی KD روی CPU'}
lines=['# مقایسهٔ KD با ویژگی‌های پویا و یادگیری گذار','',
       'تمام امتیازها روی اعتبارسنجی‌اند. به‌جز FP که میانگین تعداد مثبت کاذب در هر اجراست، همهٔ اعداد درصدند. AP از احتمال N1 محاسبه شده است. هر دور و هر بذر وزن برابر دارند. تکرار با بذر متفاوت، فرد تازه‌ای به اعتبارسنجی اضافه نمی‌کند.','',
       'کنترل از همان لایهٔ اضافه با ورودی پویای صفر و بدون زیان کمکی استفاده می‌کند. دو خروجی کمکی تغییر مرحله و تشخیص N1 را با هم یاد می‌گیرند. نام «پویا» شامل شاخص‌های آلفا، تتا، آنتروپی و سیگما است. جزئیات در [روش اجرا](../../KD_METHOD_FA.md) آمده است.','']
for cohort,mode,title in [('EDF20','offline','Sleep-EDF با BiGRU آفلاین'),('EDF20','epoch','Sleep-EDF در پایان هر اپک'),('EESM23','epoch','گوش با انتقال رمزگذار ثابت Sleep-EDF')]:
    lines+=['## '+title,'']
    for rule in ['argmax','N1>=0.50']:
        q=summary[(summary.cohort==cohort)&(summary['mode']==mode)&(summary.rule==rule)].set_index('arm')
        lines+=['### '+('بیشترین احتمال از پنج مرحله' if rule=='argmax' else 'آستانهٔ ۰٫۵ برای N1'),'',
                '| روش | AP | Macro-F1 | N1-F1 | Precision | Recall | FP | N1↔N2 | N1↔REM | N1↔W |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in ['KD_archive','KD_CPU','B','D','T','D+T']:
            if arm in q.index:
                a=q.loc[arm]
                v=[f'{a[k]:.1f}' if k=='FP' else f'{100*a[k]:.2f}' for k in ['AP','macro_F1','N1_F1','precision','recall','FP','pair_N2','pair_REM','pair_W']]
                lines.append('|'+names[arm]+'|'+'|'.join(v)+'|')
        lines.append('')
    lines+=['### اختلاف‌های زوجی با تصمیم پیش‌فرض','',
            'اعداد اختلاف بر حسب واحد درصد هستند. ستون آخر تعداد مقایسه‌هایی را نشان می‌دهد که AP و Macro-F1 هر دو بهتر شدند.','',
            '| روش | مرجع | ΔAP | ΔMacro-F1 | ΔN1-F1 | بهبود هر دو |','|---|---|---:|---:|---:|---:|']
    select=delta[(delta['mode']==mode)&(delta.rule=='argmax')&((delta.dataset=='ear')==(cohort=='EESM23'))]
    for (a,b),g in select.groupby(['model','reference'],sort=False):
        lines.append(f'|{names[a]}|{names[b]}|{100*g.AP.mean():+.2f}|{100*g.macro_F1.mean():+.2f}|{100*g.N1_F1.mean():+.2f}|{sum((g.AP>0)&(g.macro_F1>0))} از {len(g)}|')
    lines+=['','### AP در مرزها و بخش‌های دیگر','',
            '| زیرمجموعه | مرجع | کنترل | پویا | پویا و دو خروجی کمکی |','|---|---:|---:|---:|---:|']
    sel=subsets[(subsets['mode']==mode)&(subsets.cohort==cohort)&(subsets.rule=='argmax')]
    for label,g in sel.groupby('subset'):
        values=g.set_index('arm').AP
        cols=[f'{100*values[k]:.2f}' if k in values else '—' for k in ['KD_archive','B','D','D+T']]
        label={'boundary':'مرز','interior':'غیرمرز'}.get(label,label)
        lines.append('|'+label+'|'+'|'.join(cols)+'|')
    lines+=['']
lines+=['مرز برابر دو اپک متوالی با برچسب متفاوت در یک قطعهٔ پیوسته است. این دسته‌بندی فقط هنگام تحلیل خطا استفاده می‌شود. برای فرد تکراری، ابتدا بذرها در هر دور و سپس دورها در همان فرد میانگین گرفته شده‌اند. نرخ خطای جفتی برابر تعداد خطاهای دو جهت تقسیم بر کل نمونه‌های واقعی آن دو کلاس است. نرخ‌های جهت‌دار در CSV با مخرج تعداد واقعی کلاس مبدأ موجودند.','',
        '[میانگین‌ها](summary.csv) · [اجرای جداگانه](runs.csv) · [اختلاف‌ها](paired.csv) · [افراد و مرزها](subjects_and_boundaries.csv) · [مقایسه با رمزگذار CE](encoder_pairs.csv) · [کنترل صحت](checks.json)']
(out/'TABLES_FA.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
