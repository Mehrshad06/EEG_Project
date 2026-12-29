"""Validation-only temperature/recall calibration and subject bootstrap."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

CLASSES=['W','N1','N2','N3','REM']
SEED=20261228

def load_bundle(path):
    with np.load(path,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    if 'logits' not in d:
        assert np.isfinite(d['prob']).all() and np.allclose(d['prob'].sum(1),1,atol=1e-5)
        d['logits']=np.log(np.maximum(d['prob'].astype(float),1e-12))
    validate(d)
    return d

def validate(d):
    y=np.asarray(d['truth']);z=np.asarray(d['logits'])
    assert y.ndim==1 and len(y)>0 and np.isin(y,range(5)).all()
    assert z.shape==(len(y),5) and np.isfinite(z).all()
    assert all(len(d[k])==len(y) for k in ['subjects','records','epoch_ids'])
    assert len(set(zip(d['subjects'],d['records'],d['epoch_ids'])))==len(y)

def predict(p,threshold=None):
    if threshold is None:return p.argmax(1)
    other=np.array([0,2,3,4])
    return np.where(p[:,1]>=threshold,1,other[p[:,other].argmax(1)])

def metrics(y,logits,threshold=None):
    y=np.asarray(y,int);logits=np.asarray(logits,float);p=softmax(logits,axis=1);pred=predict(p,threshold)
    cm=confusion_matrix(y,pred,labels=range(5));f=f1_score(y,pred,labels=range(5),average=None,zero_division=0)
    tp=int(cm[1,1]);support=int(cm[1].sum());declared=int(cm[:,1].sum())
    confidence=p.max(1);bins=np.minimum((confidence*15).astype(int),14)
    ece=sum(float((bins==b).mean())*abs(float((p.argmax(1)[bins==b]==y[bins==b]).mean())-float(confidence[bins==b].mean())) for b in range(15) if (bins==b).any())
    r=dict(epochs=len(y),N1_support=support,N1_AP=float(average_precision_score(y==1,p[:,1])) if support else 0.,
           N1_AP_defined=int(support>0),Macro_F1=float(f.mean()),N1_F1=float(f[1]),N1_Precision=tp/declared if declared else 0.,
           N1_precision_defined=int(declared>0),N1_Recall=tp/support if support else 0.,N1_FP=declared-tp,
           NLL=float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y])),
           Brier=float(np.square(p-np.eye(5)[y]).sum(1).mean()),ECE=float(ece))
    for j in [0,2,4]:
        for a,b in [(1,j),(j,1)]:
            key=CLASSES[a]+'_as_'+CLASSES[b];r[key]=int(cm[a,b]);r[key+'_rate']=float(cm[a,b]/max(1,cm[a].sum()))
    assert all(np.isfinite(v) for v in r.values())
    return r

def temperature(logits,y):
    logits=np.asarray(logits,float);y=np.asarray(y,int)
    def nll(logt):
        z=logits/np.exp(logt)
        return float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y]))
    result=minimize_scalar(nll,bounds=(-4.,4.),method='bounded',options={'xatol':1e-7})
    assert result.success and np.isfinite(result.fun)
    return float(np.exp(result.x))

def recall_threshold(p,y,recall):
    assert 0<=recall<=1
    scores=np.sort(np.asarray(p)[np.asarray(y)==1])[::-1]
    if not len(scores):raise ValueError('Validation must contain N1')
    if recall==0:return float(np.nextafter(1.,2.))
    return float(scores[min(len(scores)-1,max(0,int(np.ceil(recall*len(scores)))-1))])

def calibrate(validation,test,reference_recall=None):
    validate(validation);validate(test)
    assert set(validation['subjects']).isdisjoint(test['subjects']),'Calibration/test person overlap'
    t=temperature(validation['logits'],validation['truth']);vp=softmax(validation['logits']/t,axis=1)
    if reference_recall is None:reference_recall=metrics(validation['truth'],validation['logits'])['N1_Recall']
    cutoff=recall_threshold(vp[:,1],validation['truth'],reference_recall)
    artifact=dict(T=t,N1_threshold=cutoff,target_validation_recall=float(reference_recall),fit_subjects=sorted(set(validation['subjects'].tolist())),fit_scope='validation_only')
    rows=[]
    for state,z in [('raw',test['logits']),('temperature',test['logits']/t)]:
        rules=[('argmax',None),('fixed_0.5',.5)]
        if state=='temperature':rules.append(('validation_matched_recall',cutoff))
        for rule,thr in rules:
            for subject in sorted(set(test['subjects'])):
                m=test['subjects']==subject
                rows.append(dict(subject=str(subject),calibration=state,rule=rule,**metrics(test['truth'][m],z[m],thr)))
    return artifact,rows

def aggregate(rows,n_boot=10000,seed=SEED):
    assert rows and len({r['subject'] for r in rows})==len(rows)
    rng=np.random.default_rng(seed);ix=rng.integers(0,len(rows),(n_boot,len(rows)));out={}
    for k,v in rows[0].items():
        if not isinstance(v,(int,float,np.number)):continue
        x=np.array([r[k] for r in rows],float);boot=x[ix].mean(1)
        out[k]=dict(mean=float(x.mean()),std=float(x.std(ddof=1)) if len(x)>1 else 0.,median=float(np.median(x)),IQR=float(np.quantile(x,.75)-np.quantile(x,.25)),CI95=np.quantile(boot,[.025,.975]).tolist(),n_subjects=len(x))
    return out

def paired(a,b,n_boot=10000,seed=SEED):
    da={r['subject']:r for r in a};db={r['subject']:r for r in b}
    assert len(da)==len(a) and len(db)==len(b) and da.keys()==db.keys()
    subjects=sorted(da);rng=np.random.default_rng(seed);ix=rng.integers(0,len(subjects),(n_boot,len(subjects)));out={}
    for k,v in da[subjects[0]].items():
        if not isinstance(v,(int,float,np.number)):continue
        x=np.array([db[s][k]-da[s][k] for s in subjects],float)
        lower=k in ['N1_FP','NLL','Brier','ECE'] or '_as_' in k
        out[k]=dict(mean_delta=float(x.mean()),CI95=np.quantile(x[ix].mean(1),[.025,.975]).tolist(),n_improved=int(np.sum(x<0) if lower else np.sum(x>0)),n_subjects=len(subjects),direction='lower' if lower else 'higher')
    return out

def audit_nested(root):
    results=[]
    for fold in sorted(Path(root).glob('fold*'))[:3]:
        for arm in ['teacher','student_ce','student_kd']:
            d=load_bundle(fold/arm/'validation_predictions.npz');raw=metrics(d['truth'],d['logits']);cross=[]
            # Cross-calibration is diagnostic because the checkpoint used this validation set.
            for s in sorted(set(d['subjects'])):
                test={k:v[d['subjects']==s] for k,v in d.items() if k in ['truth','logits','subjects','records','epoch_ids']}
                val={k:v[d['subjects']!=s] for k,v in d.items() if k in test}
                _,rows=calibrate(val,test);cross.extend(rows)
            post=[r for r in cross if r['calibration']=='temperature' and r['rule']=='argmax']
            results.append(dict(fold=fold.name,arm=arm,scope='validation diagnostic, not independent test',raw_pooled=raw,
                                cross_calibrated_subject_mean={k:float(np.mean([r[k] for r in post])) for k in raw},subjects=cross))
    return results

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--nested-root',type=Path);ap.add_argument('--validation',type=Path);ap.add_argument('--test',type=Path);ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.nested_root:
        report=dict(scope='read-only validation audit; cross-calibration diagnostic',arms=audit_nested(a.nested_root));print('Validated',len(report['arms']),'arms')
    else:
        if not a.validation or not a.test:ap.error('Supply --nested-root or --validation and --test')
        artifact,rows=calibrate(load_bundle(a.validation),load_bundle(a.test));report=dict(calibration=artifact,subjects=rows)
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2),encoding='utf8')
    else:print(json.dumps(report,indent=2))
