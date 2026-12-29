"""Validation feature attribution and person-level sensitivity, no new fit."""
from kd_inputs import KD, FOLDS, sha, np, json
from screen import metrics, csv_write
from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_recall_curve, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent/'results/specificity'
rows=[]
persons=[]
for fold in FOLDS+['ear']:
    mode='epoch' if fold=='ear' else 'offline'
    reference=KD/(fold+'_'+mode+'_scores.npz')
    with np.load(reference) as a:
        y=a['truth']
        sid=a['subject']
        assert len(set(zip(a['record'],a['ids'])))==len(y)
        for seed in [433,434,435]:
            with np.load(KD/f'specificity_{fold}_{seed}.npz') as z:
                assert str(z['ref'])==sha(reference)
                pred={k:z[k] for k in ['A','R','O','RO']}
            pred.update({k:a[f'{k}_{seed}'] for k in ['B','D','D+T']})
            if fold!='ear':pred['KD']=a['KD_archive_0']
            for model,p in pred.items():
                assert p.shape==(len(y),5)
                assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
                pp,rr,_=precision_recall_curve(y==1,p[:,1])
                for rule in ['argmax','N1>=0.50']:
                    m=metrics(y,p,rule)
                    assert np.isclose(m['AP'],-np.dot(np.diff(rr),pp[:-1]))
                    decision=p.argmax(1)
                    if rule!='argmax':
                        other=np.array([0,2,3,4])
                        decision=np.where(p[:,1]>=.5,1,other[p[:,other].argmax(1)])
                    assert np.isclose(m['macro_F1'],f1_score(y,decision,labels=range(5),average='macro',zero_division=0))
                    rows.append(dict(cohort='EESM23' if fold=='ear' else 'EDF20',fold=fold,seed=seed,model=model,rule=rule,**m))
                for person in np.unique(sid):
                    sel=sid==person
                    persons.append(dict(cohort='EESM23' if fold=='ear' else 'EDF20',fold=fold,seed=seed,model=model,person=person,
                                        **metrics(y[sel],p[sel],'argmax')))
df=pd.DataFrame(rows)
ps=pd.DataFrame(persons)
assert len(df)==186 and not df.duplicated(['fold','seed','model','rule']).any()
assert (df.TP+df.FN==df.true_N1).all()
csv_write(OUT/'runs.csv',df.to_dict('records'))
csv_write(OUT/'persons_raw.csv',ps.to_dict('records'))
cols=['AP','macro_F1','N1_F1','precision','recall','FP','pair_N2','pair_REM','pair_W']
avg=df.groupby(['cohort','model','rule'])[cols].mean().reset_index()
csv_write(OUT/'summary.csv',avg.to_dict('records'))
# Equal person weight, first average folds and seeds within a person.
person=ps.groupby(['cohort','person','model'])[cols].mean().reset_index()
csv_write(OUT/'persons.csv',person.to_dict('records'))
contrasts=[('D','B'),('D','RO'),('A','B'),('R','B'),('O','B'),('RO','B'),('D+T','D'),('D','KD')]
deltas=[]
leave=[]
for cohort,part in person.groupby('cohort'):
    for a,b in contrasts:
        aa=part[part.model==a].set_index('person')
        bb=part[part.model==b].set_index('person')
        if len(bb)!=len(aa):continue
        assert aa.index.equals(bb.index)
        difference=aa[cols]-bb[cols]
        for person_id,r in difference.iterrows():
            deltas.append(dict(cohort=cohort,person=person_id,model=a,reference=b,**r.to_dict()))
        for person_id in difference.index:
            value=difference.drop(person_id).mean()
            leave.append(dict(cohort=cohort,excluded_person=person_id,model=a,reference=b,**value.to_dict()))
csv_write(OUT/'person_deltas.csv',deltas)
csv_write(OUT/'leave_one_person_out.csv',leave)
names={'KD':'KD اصلی','B':'لایهٔ کنترل','A':'فقط آلفا','R':'شیب تتا به آلفا','O':'آنتروپی و سیگما','RO':'شیب، آنتروپی و سیگما','D':'بستهٔ کامل','D+T':'بستهٔ کامل با گذار'}
text=['# سهم آلفا و پایداری بین افراد','',
      '**نتیجهٔ عملی** مدل KD با لایهٔ اصلاحی و بستهٔ کامل هنوز گزینهٔ اصلی مطالعهٔ توسعه‌ای است. شاخص‌های مستقیم آلفا سهم مثبتی در میانگین دارند. این سهم در همهٔ افراد تکرار نمی‌شود. افزودن خروجی‌های کمکی گذار در مسیر آفلاین پشتوانهٔ کافی ندارد. برای تصمیم‌گیری دربارهٔ آموزش گسترده، ارزیابی افراد تازه لازم است. هیچ آموزش GPU یا آزمون بیرونی در این مرحله انجام نشد.','',
      'این آزمایش ادامهٔ غربالگری قبلی روی دادهٔ اعتبارسنجی است. وزن‌های KD ثابت‌اند و مدل کمکی با همان هشت دوره و سه بذر آموزش دیده است. همهٔ اعداد درصدند، جز FP که میانگین تعداد در هر اجراست. مقایسهٔ Sleep-EDF آفلاین و مقایسهٔ گوش در پایان هر اپک است.','',
      'آلفا شامل افت آلفا، IAF محاسبه‌شده با گذشته و رخدادهای آلفاست. شیب تتا به آلفا در گروه جدا قرار دارد. بستهٔ کامل هر سه گروه را دارد. صفرکردن ستون‌های غایب، ابعاد و مقداردهی اولیه را یکسان نگه می‌دارد.','']
for cohort in ['EDF20','EESM23']:
    for rule in ['argmax','N1>=0.50']:
        q=avg[(avg.cohort==cohort)&(avg.rule==rule)].set_index('model')
        text+=['## '+cohort+' — '+rule,'','| مدل | AP | Macro-F1 | N1-F1 | Precision | Recall | FP |','|---|---:|---:|---:|---:|---:|---:|']
        for k in names:
            if k not in q.index:continue
            r=q.loc[k]
            values=[f'{r[c]:.1f}' if c=='FP' else f'{100*r[c]:.2f}' for c in cols[:6]]
            text.append('|'+names[k]+'|'+'|'.join(values)+'|')
        text.append('')
    text+=['## '+cohort+' و تغییر نتیجه با کنارگذاشتن یک فرد از تحلیل','',
           'برای افراد تکراری، ابتدا نتایج بذرها و دورها در هر فرد میانگین گرفته شده‌اند. در این بررسی مدل دوباره آموزش ندیده است. ستون‌ها اختلاف معیار بر حسب واحد درصد و دامنهٔ میانگین اختلاف پس از حذف یک فرد از تحلیل هستند.','',
           '| روش نسبت به مرجع | ΔAP فردمحور | دامنهٔ ΔAP | افراد با AP بهتر | ΔMacro-F1 فردمحور | دامنهٔ ΔMacro-F1 |','|---|---:|---:|---:|---:|---:|']
    ds=pd.DataFrame(deltas)
    ls=pd.DataFrame(leave)
    for a,b in contrasts:
        d=ds[(ds.cohort==cohort)&(ds.model==a)&(ds.reference==b)]
        l=ls[(ls.cohort==cohort)&(ls.model==a)&(ls.reference==b)]
        if d.empty:continue
        text.append(f'|{names[a]} نسبت به {names[b]}|{100*d.AP.mean():+.2f}|{100*l.AP.min():+.2f} تا {100*l.AP.max():+.2f}|{sum(d.AP>0)} از {len(d)}|{100*d.macro_F1.mean():+.2f}|{100*l.macro_F1.min():+.2f} تا {100*l.macro_F1.max():+.2f}|')
    text.append('')
text+=['هفت فرد یکتا در سه دور Sleep-EDF و دو فرد در گوش داریم. AP به فراوانی N1 وابسته است و اختلاف سطح آن بین افراد بدون توجه به فراوانی کلاس قابل تفسیر نیست. این تحلیل حساسیت جای اعتبارسنجی خارجی را نمی‌گیرد. انتخاب وزن‌های رمزگذار قبلاً از همین اعتبارسنجی استفاده کرده است. حذف یک فرد از تحلیل، وابستگی افراد آموزش و اعتبارسنجی بین دورها را از بین نمی‌برد.','',
       '[نتایج هر اجرا](runs.csv) · [نتایج هر فرد](persons.csv) · [اختلاف هر فرد](person_deltas.csv) · [تحلیل حذف فرد](leave_one_person_out.csv)']
(OUT/'REPORT_FA.md').write_text('\n'.join(text)+'\n',encoding='utf8')
(OUT/'checks.json').write_text(json.dumps(dict(rows=len(df),persons={k:int(v.person.nunique()) for k,v in person.groupby('cohort')},code_sha256={f.name:sha(f) for f in [Path(__file__),Path(__file__).with_name('kd_specificity.py')]},scope='validation only; no refit for leave-one-person-out'),indent=2))
fig,axes=plt.subplots(1,2,figsize=(11,4),gridspec_kw={'width_ratios':[2,1]})
for ax,cohort in zip(axes,['EDF20','EESM23']):
    ds=pd.DataFrame(deltas)
    people=sorted(ds.loc[ds.cohort==cohort,'person'].unique())
    for shift,(a,b,label) in zip([-.22,0,.22],[('A','B','Alpha vs control'),('D','B','Full vs control'),('D','RO','Alpha added to other features')]):
        d=ds[(ds.cohort==cohort)&(ds.model==a)&(ds.reference==b)].set_index('person')
        ax.bar(np.arange(len(people))+shift,100*d.loc[people,'AP'],width=.21,label=label)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set_xticks(np.arange(len(people)),people,rotation=45,ha='right')
    ax.set_title(cohort)
    ax.set_ylabel('N1 AP difference (percentage points)')
axes[0].legend(fontsize=8)
fig.suptitle('Validation sensitivity by person; averaged across seeds and repeated folds')
fig.tight_layout()
fig.savefig(OUT/'person_AP_deltas.png',dpi=160)
plt.close(fig)
print(avg[avg.rule=='argmax'][['cohort','model','AP','macro_F1','N1_F1']].round(5).to_string(index=False))
print(pd.DataFrame(deltas).groupby(['cohort','model','reference'])[['AP','macro_F1']].mean().round(5))
