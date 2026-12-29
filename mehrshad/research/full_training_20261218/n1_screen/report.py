"""Assemble validation-only tables and independently check archived probabilities."""
from screen import ARMS, OUT, CACHE, HERE, read, np, json, sha
import pandas as pd
from sklearn.metrics import precision_recall_curve,classification_report
from html import escape

sets=['fold01','fold02','fold03','pilot','ear']
all_rows=[]
checks=[]
for key in sets+['offline_'+n for n in sets if n!='ear']:
    df=pd.read_csv(OUT/(key+'_metrics.csv'))
    is_off=key.startswith('offline')
    with np.load(CACHE/(key+'_validation.npz')) as z:
        y=z['truth']
        assert len(np.unique(z['subjects'])) in [2,3,4]
        for arm,sub in df.groupby('arm'):
            prob=z[arm]
            p,r,_=precision_recall_curve(y==1,prob[:,1])
            ap=-np.dot(np.diff(r),p[:-1])
            for row in sub.itertuples():
                assert abs(row.AP-ap)<1e-6
                pred=prob.argmax(1)
                if row.rule!='argmax':
                    others=np.array([0,2,3,4])
                    pred=np.where(prob[:,1]>=.5,1,others[prob[:,others].argmax(1)])
                cr=classification_report(y,pred,labels=list(range(5)),output_dict=True,zero_division=0)
                assert np.isclose(cr['macro avg']['f1-score'],row.macro_F1)
                assert np.isclose(cr['1']['f1-score'],row.N1_F1)
                assert np.count_nonzero((pred==1)&(y!=1))==row.FP
                for j,k in [(2,'N2'),(4,'REM'),(0,'W')]:
                    errors=((y==1)&(pred==j))|((y==j)&(pred==1))
                    assert np.isclose(errors.sum()/np.isin(y,[1,j]).sum(),getattr(row,'pair_'+k))
        checks.append(dict(source=key,n=len(y),subjects=np.unique(z['subjects']).tolist(),rules_checked=len(df)))
    if not is_off:
        df=df[~df.offline]
    df=df.assign(seed=433,path='offline' if is_off else 'epoch')
    all_rows.append(df)
    if key in ('ear','fold01','fold02','fold03'):
        all_rows.append(pd.read_csv(OUT/(key+'_repeats.csv')).assign(path='epoch',offline=False))
    if key in ('ear','pilot'):
        all_rows.append(pd.read_csv(OUT/(key+'_reference.csv')).assign(path='legacy',seed=0))
data=pd.concat(all_rows,ignore_index=True)
data['cohort']=data.dataset.map(lambda x:'EDF' if x.startswith('fold') else x)
assert not data.duplicated(['path','dataset','arm','seed','rule']).any()
assert (data.TP+data.FN==data.true_N1).all()
assert np.allclose(data.N1_F1,2*data.TP/(2*data.TP+data.FP+data.FN))
assert data.groupby(['path','dataset','arm','seed']).AP.nunique().max()==1
assert set(data.loc[data.dataset=='pilot','n'])=={8083}
assert set(data.loc[data.dataset=='ear','n'])=={2840}
data.to_csv(OUT/'all_runs.csv',index=False,encoding='utf-8-sig')
summary=data.groupby(['path','cohort','arm','rule'],sort=False)
cols=['AP','macro_F1','N1_F1','precision','recall','FP','pair_N2','pair_REM','pair_W',
      'N1_to_N2','N2_to_N1','N1_to_REM','REM_to_N1','N1_to_W','W_to_N1']
means=summary[cols].mean().assign(runs=summary.size()).reset_index()
means.to_csv(OUT/'comparison.csv',index=False,encoding='utf-8-sig')
assert (data.precision.isna()==((data.TP+data.FP)==0)).all()
paired=[]
for (path,group,seed,rule),v in data[data.path!='legacy'].groupby(['path','dataset','seed','rule']):
    v=v.set_index('arm')
    for a,b in [('D','B'),('T','B'),('S','B'),('D+T','B'),('D+T','D'),('D+S+T','D+T'),('D+T','original_student_ce'),('D+T','original_student_kd')]:
        if b in v.index:
            paired.append(dict(path=path,dataset=group,seed=seed,rule=rule,model=a,reference=b,
                               **{k:v.loc[a,k]-v.loc[b,k] for k in cols}))
pd.DataFrame(paired).to_csv(OUT/'paired_deltas.csv',index=False,encoding='utf-8-sig')
(OUT/'checks.json').write_text(json.dumps(dict(verified=checks,all_rows=len(data),no_outer_test_scored=True,
    code={p.name:sha(p) for p in HERE.glob('*.py')}),indent=2))
print('checked',len(data),'rows')
def fmt(x):
    return '—' if pd.isna(x) else f'{100*x:.2f}'
def table(q,arms):
    df=q.set_index('arm')
    lines=['|مدل| AP | Macro-F1 | F1 N1 | Precision | Recall | FP | N1↔N2 | N1↔REM | N1↔W |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in arms:
        a=df.loc[arm]
        lines.append('|'+arm+'|'+'|'.join(f'{a[k]:.1f}' if k=='FP' else fmt(a[k]) for k in cols[:9])+'|')
    return '\n'.join(lines)
sections=[]
for path,cohort,title in [('epoch','EDF','Sleep-EDF · سه دور × سه بذر'),('epoch','ear','EESM23 · دو فرد اعتبارسنجی × سه بذر'),('offline','EDF','مقایسهٔ آفلاین · سه دور × یک بذر'),('epoch','pilot','پایلوت ۸٬۰۸۳ اپکی · مسیر علّی'),('offline','pilot','پایلوت ۸٬۰۸۳ اپکی · مسیر آفلاین'),('legacy','pilot','بازتولید رگرسیون قبلی · پایلوت'),('legacy','ear','بازتولید رگرسیون قبلی · گوش با فیلتر آفلاین')]:
    block=means[(means.path==path)&(means.cohort==cohort)]
    for rule in ['argmax','N1>=0.50']:
        q=block[block.rule==rule]
        arms=(['original_student_ce','original_student_kd','frozen_CE_CPU'] if path=='offline' else [])+ARMS
        if path=='legacy':
            arms=q.arm.tolist()
        sections.append('## '+title+' · '+rule+'\n\n'+table(q,arms))
        if path=='epoch':
            sections.append('### تک‌گروه‌ها فقط با بذر ۴۳۳ · '+rule+'\n\n'+table(data[(data.path==path)&(data.cohort==cohort)&(data.seed==433)&(data.rule==rule)].groupby('arm')[cols].mean().reset_index(),['B','attenuation','IAF','alpha_burst','slope90','entropy','sigma']))
intro="""# غربالگری N1 روی دادهٔ اعتبارسنجی

**تصمیم** روی Sleep-EDF مقایسهٔ محدود D+T با D ارزش ادامه دارد. برتری D+T نسبت به D کوچک است. مدل اصلی KD در ارزیابی آفلاین همچنان جلوتر است. روی EESM23 شواهد کافی برای گسترش آموزش وجود ندارد.

در دو ردیف رگرسیون قدیمی گوش، آستانهٔ ۰٫۵ هیچ نمونه‌ای را N1 اعلام نکرده است. Precision در این وضعیت تعریف نمی‌شود و با خط تیره نمایش داده می‌شود.

B پایهٔ سبک روی بردار ثابت دانش‌آموز و تغییر آن از اپک قبل است. D بستهٔ پویای طیفی، S سه متخصص دودویی و T نظارت کمکی تغییر مرحله و N1 است. معیارها درصدند. FP میانگین تعداد در هر اجراست. در آستانهٔ ثابت، N1 با احتمال حداقل ۰٫۵ انتخاب می‌شود و در غیر این صورت بهترین کلاس دیگر برنده است. AP همان Average Precision پلکانی است. عدد جفتی برابر مجموع اشتباهات دو جهت تقسیم بر تعداد واقعی دو کلاس است. نرخ هر جهت با مخرج کلاس مبدأ داخل CSV است.

میانگین‌ها وزن برابر برای هر دور و بذر دارند. سه دور اعتبارسنجی هفت فرد یکتا دارند و مستقل نیستند. بذرهای متفاوت فرد تازه ایجاد نمی‌کنند. وزن رمزگذار قبلاً با همین اعتبارسنجی انتخاب شده است. این نتایج برای غربالگری‌اند. فایل README_FA.md روش، اعداد مرجع و محدودیت‌های علّیت را شرح می‌دهد.
"""
(OUT/'REPORT_FA.md').write_text(intro+'\n\n'+'\n\n'.join(sections)+'\n',encoding='utf8')
