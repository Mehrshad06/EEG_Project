"""Validation only. No access to outer prediction files or test signals."""
import os
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.signal import welch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,f1_score,accuracy_score

W=Path(__file__).resolve().parent
OLD=W.parent/'n1_kd_20261216'
D=W.parents[1]/'data/eesm/processed/ds005178'
OUT=W/'reports'
STAGES=['W','N1','N2','N3','REM']

def read(f):
    return json.loads(f.read_text(encoding='utf-8'))

def write(name,rows):
    if not rows:
        return
    dest=OUT/name
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,dest)

def errors(name,y,p,sid,rec,idx):
    # Both sides of a true transition count. Never bridge nights or rejected epochs.
    change=(rec[1:]==rec[:-1])&(sid[1:]==sid[:-1])&(np.diff(idx)==1)&(y[1:]!=y[:-1])
    boundary=np.r_[change,False]|np.r_[False,change]
    for person in ['ALL',*np.unique(sid)]:
        use=(sid==person) if person!='ALL' else np.ones(len(y),bool)
        for region,mask in [('all',use),('transition',use&boundary),('other',use&~boundary)]:
            if not mask.any():
                continue
            cm=confusion_matrix(y[mask],p[mask],labels=range(5))
            tp=int(cm[1,1])
            n=int(cm[1].sum())
            predicted=int(cm[:,1].sum())
            yield dict(model=name,subject=person,region=region,epochs=int(mask.sum()),true_N1=n,
                       predicted_N1=predicted,N1_recall=tp/n if n else None,
                       N1_precision=tp/predicted if predicted else None,
                       N1_F1=2*tp/(n+predicted) if n+predicted else None,
                       **{'N1_to_'+k:int(cm[1,j]) for j,k in enumerate(STAGES)},
                       **{k+'_to_N1':int(cm[j,1]) for j,k in enumerate(STAGES) if j!=1})

def audit():
    rows=[]
    for folder in [*sorted((W/'runs/nested20').glob('fold*')),W/'runs/eesm23']:
        for arm in ['teacher','student_ce','student_kd']:
            f=folder/arm/'validation_predictions.npz'
            if not (f.parent/'complete.json').exists():
                continue
            with np.load(f) as a:
                assert np.isfinite(a['prob']).all()
                rows.extend(errors(folder.name+'/'+arm,a['truth'],a['prob'].argmax(1),a['subjects'],a['records'],a['epoch_ids']))
    write('N1_validation_by_subject.csv',rows)

def features(x,ids):
    chunks=[]
    for i in range(0,len(x),100):
        f,ps=welch(x[i:i+100],fs=100,nperseg=400,noverlap=200,axis=-1)
        def band(lo,hi):
            return np.log(np.maximum(ps[..., (f>=lo)&(f<hi)].sum(-1)*.25,1e-12))
        chunks.append(np.stack([band(*b) for b in [(.5,4),(4,8),(12,16),(16,30),(30,40),(8,12)]],axis=-1))
    power=np.concatenate(chunks)
    # Applied separately per night. A gap resets the backward difference.
    diff=np.diff(power,axis=0,prepend=power[:1])
    diff[np.r_[True,np.diff(ids)!=1]]=0
    base=np.concatenate([power[:,:,:5],diff[:,:,:5]],axis=-1)
    alpha=np.stack([power[:,:,5],diff[:,:,5],power[:,:,5]-power[:,:,1]],axis=-1)
    return base,alpha

def records(ear):
    if ear:
        groups=read(OLD/'reports/subject_split_proposed.json')['splits']['ds005178']
        ready=read(W/'eesm23_prepared.json')
        for group in ['train','val']:
            for sid in groups[group]:
                nights=[n for n in ready['usable_sessions'] if n.startswith(sid+'/')]
                assert nights
                for n in nights:
                    yield group,sid,n,D/n
    else:
        groups=read(OLD/'subject_split.json')
        for group in ['train','val']:
            for r in groups[group]:
                yield group,r['subject'],r['record'],OLD/'cache'/r['record']

def fit(x,y,target=None,n1_weight=1):
    scale=StandardScaler().fit(x)
    z=scale.transform(x)
    model=LogisticRegression(max_iter=500,C=1.)
    if target is None:
        model.fit(z,y,sample_weight=np.where(y==1,n1_weight,1.))
    else:
        # Weighted rows implement cross entropy on a distribution over the five stages.
        model.fit(np.repeat(z,5,axis=0),np.tile(np.arange(5),len(y)),sample_weight=target.ravel())
    assert model.n_iter_.max()<500 and np.array_equal(model.classes_,np.arange(5))
    return lambda x:model.predict_proba(scale.transform(x))

def ablation(ear):
    name='EESM23' if ear else 'EDF20_pilot'
    pieces=[]
    for group,sid,rec,folder in records(ear):
        y=np.load(folder/'y.npy')
        ids=np.load(folder/'ids.npy')
        x=np.load(folder/'x.npy',mmap_mode='r')
        assert len(x)==len(y)==len(ids) and np.all(np.diff(ids)>0)
        b,a=features(x,ids)
        teacher=np.concatenate([b,a],axis=-1)[:,1 if ear else 0:].reshape(len(x),-1)
        pieces.append((b[:,0],a[:,0],teacher,y,ids,np.repeat(sid,len(y)),np.repeat(rec,len(y)),np.repeat(group,len(y))))
    b,a,t,y,ids,sid,rec,group=map(np.concatenate,zip(*pieces))
    train=group=='train'
    val=group=='val'
    assert not set(sid[train])&set(sid[val])
    assert (len(set(sid[train])),len(set(sid[val])))==((6,2) if ear else (12,4))
    teacher=fit(t[train],y[train])
    targets=.5*np.eye(5)[y[train]]+.5*teacher(t[train])
    assert np.allclose(targets.sum(1),1)
    scores=[]
    errs=[]
    for alpha in [False,True]:
        x=np.c_[b,a] if alpha else b
        for kd in [False,True]:
            model=fit(x[train],y[train],targets if kd else None)
            pred=model(x[val]).argmax(1)
            label=('base+alpha' if alpha else 'base')+('+KD' if kd else '')
            scores.append(dict(cohort=name,model=label,train_subjects=len(set(sid[train])),val_subjects=len(set(sid[val])),
                               val_epochs=int(val.sum()),accuracy=accuracy_score(y[val],pred),
                               macro_F1=f1_score(y[val],pred,labels=range(5),average='macro'),
                               N1_F1=f1_score(y[val],pred,labels=[1],average=None)[0]))
            errs.extend(errors(label,y[val],pred,sid[val],rec[val],ids[val]))
    # Separate exploratory fifth arm, prompted by very low validation N1 recall.
    # One fixed rule using train frequencies only, no threshold search.
    weight=float(np.clip(np.sqrt((y[train]==2).sum()/(y[train]==1).sum()),1,4))
    pred=fit(np.c_[b,a][train],y[train],n1_weight=weight)(np.c_[b,a][val]).argmax(1)
    label='base+alpha+N1weight'
    scores.append(dict(cohort=name,model=label,train_subjects=len(set(sid[train])),val_subjects=len(set(sid[val])),
                       val_epochs=int(val.sum()),accuracy=accuracy_score(y[val],pred),
                       macro_F1=f1_score(y[val],pred,labels=range(5),average='macro'),
                       N1_F1=f1_score(y[val],pred,labels=[1],average=None)[0]))
    for row in scores:
        row['N1_weight']=weight if row['model']==label else 1.
    errs.extend(errors(label,y[val],pred,sid[val],rec[val],ids[val]))
    write(name+'_alpha_KD_validation.csv',scores)
    write(name+'_N1_validation.csv',errs)
    print(name,scores,flush=True)

def report():
    def rows(name):
        with (OUT/name).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    lines=['# بررسی آلفا و خطاهای N1 روی اعتبارسنجی','',
           'این مطالعهٔ اکتشافی روی دادهٔ اعتبارسنجی اجرا می‌شود. امتیازهای آزمون در جدول اصلی جداگانه‌اند. تنظیمات شبکه‌های در حال آموزش ثابت مانده‌اند.',
           '', 'در هر گروه، رگرسیون لجستیک چندکلاسه روی افراد و اپک‌های یکسان مقایسه می‌شود. پایه شامل لگاریتم توان پنج بازهٔ ۰٫۵ تا ۴، ۴ تا ۸، ۱۲ تا ۱۶، ۱۶ تا ۳۰ و ۳۰ تا ۴۰ هرتز و تغییر آن‌ها نسبت به اپک قبلی است. ویژگی‌های آلفا شامل لگاریتم توان ۸ تا کمتر از ۱۲ هرتز، تغییر آن و لگاریتم نسبت آلفا به تتا هستند. تغییر در شروع شب و پس از وقفه صفر می‌شود. وضعیت چشم برچسب خواب نیست.',
           '', 'استانداردسازی فقط روی آموزش برازش می‌شود. در KD هدف آموزشی از میانگین برچسب واقعی و احتمال یک معلم لجستیک روی همان دادهٔ آموزش ساخته می‌شود. معلم به آلفا و EOG دسترسی دارد. بنابراین مقایسهٔ مستقیم اثر افزودن آلفا به ورودی دانش‌آموز بدون KD روشن‌تر است. در EDF ورودی دانش‌آموز EEG سر و در EESM اختلاف RT و LT دو گوش است.',
           '', 'ردیف پنجم پس از مشاهدهٔ تشخیص ضعیف N1 در اعتبارسنجی EDF اضافه شد. تنها تغییر نسبت به مدل آلفای بدون KD افزایش وزن N1 بر اساس ریشهٔ نسبت تعداد N2 به N1 آموزش، محدود به بازهٔ ۱ تا ۴ است. این ردیف برای انتخاب فرضیه است و برآورد مستقل تعمیم نیست.','']
    for name in ['EDF20_pilot','EESM23']:
        f=name+'_alpha_KD_validation.csv'
        if not (OUT/f).exists():
            lines.append('نتیجهٔ '+name+' هنوز آماده نیست.')
            continue
        lines+=['## '+name,'','|مدل|اپک|دقت ٪|Macro F1 ٪|F1 مرحلهٔ N1 ٪|دقت مثبت N1 ٪|یادآوری N1 ٪|','|---|---:|---:|---:|---:|---:|---:|']
        err={r['model']:r for r in rows(name+'_N1_validation.csv') if r['subject']=='ALL' and r['region']=='all'}
        for r in rows(f):
            e=err[r['model']]
            values=[r['accuracy'],r['macro_F1'],r['N1_F1'],e['N1_precision'],e['N1_recall']]
            lines.append('|'+r['model']+'|'+r['val_epochs']+'|'+'|'.join(f'{100*float(v):.2f}' if v else '—' for v in values)+'|')
        lines.append('')
    lines+=['## خطاهای شبکه‌های عمیق در اعتبارسنجی','','مرز شامل دو اپک مجاور با برچسب متفاوت در یک شب پیوسته است. آرشیو CSV جزئیات هر فرد و جهت معکوس خطا را دارد. تکرار افراد در اعتبارسنجی دورها ممکن است و نتایج دورها با هم جمع نشده‌اند. فقط مدل‌های پایان‌یافته نمایش داده می‌شوند.','','|مدل|N1 واقعی|به W|به N2|به N3|به REM|F1 مرز ٪|F1 سایر ٪|','|---|---:|---:|---:|---:|---:|---:|---:|']
    aggregate={(r['model'],r['region']):r for r in rows('N1_validation_by_subject.csv') if r['subject']=='ALL'}
    for (model,region),r in aggregate.items():
        if region=='all':
            values=[aggregate.get((model,k),{}).get('N1_F1') for k in ['transition','other']]
            lines.append('|'+model+'|'+'|'.join(r[k] for k in ['true_N1','N1_to_W','N1_to_N2','N1_to_N3','N1_to_REM'])+'|'+'|'.join(f'{100*float(v):.2f}' if v else '—' for v in values)+'|')
    (OUT/'VALIDATION_FA.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def refresh():
    audit()
    if (W/'eesm23_prepared.json').exists() and not (OUT/'EESM23_N1_validation.csv').exists():
        ablation(True)
    report()

if __name__=='__main__':
    audit()
    if 'edf' in sys.argv:
        ablation(False)
    if 'ear' in sys.argv:
        ablation(True)
    report()
