"""Independent single-channel baseline inspired by reviewed Kaggle notebooks.

Sources: chinhde/gmm-hmm-new-method (subepoch variability) and
chinhde/gmm-hmm-sleep-staging (supervised Gaussian emissions/Viterbi).
No external notebook is executed. Only frozen train/validation are read.
"""
from pathlib import Path
import json, sys, time
import numpy as np
from scipy.signal import welch
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
import joblib
import sleep_pipeline as p

OUT=p.WORK/'runs/kaggle_inspired_validation'; OUT.mkdir(parents=True,exist_ok=True)
BANDS=[(.5,2),(2,4),(4,8),(8,12),(12,16),(16,30),(30,45)]

def features(record):
    stem=Path(record['path']).stem; source=p.CACHE/stem
    dest=OUT/'features'/f'{stem}.npz'; dest.parent.mkdir(exist_ok=True)
    y=np.load(source/'y.npy'); epoch=np.load(source/'epoch.npy')
    if dest.exists():
        with np.load(dest) as z:return z['X'],z['y'],z['ids']
    x=np.load(source/'x.npy',mmap_mode='r'); ids=np.flatnonzero(y>=0); parts=[]
    for start in range(0,len(ids),128):
        z=np.asarray(x[ids[start:start+128]],dtype=np.float64)
        sub=z.reshape(-1,6,500)
        f,ps=welch(sub,fs=100,nperseg=200,noverlap=100,window='hamming',axis=-1)
        total=np.trapezoid(ps[..., (f>=.5)&(f<=45)],f[(f>=.5)&(f<=45)],axis=-1)+1e-12
        powers=np.stack([np.trapezoid(ps[...,(f>=lo)&(f<=hi)],f[(f>=lo)&(f<=hi)],axis=-1)+1e-12 for lo,hi in BANDS],axis=-1)
        rel=np.log(np.maximum(powers.mean(1)/total.mean(1)[:,None],1e-12))
        variability=np.log(powers).std(1)
        rms=np.log(np.sqrt(np.mean(z*z,axis=1))+1e-12)[:,None]
        parts.append(np.column_stack([rel,rms,variability]).astype('float32'))
    X=np.concatenate(parts); result=(X,y[ids],epoch[ids])
    np.savez_compressed(dest,X=X,y=result[1],ids=result[2]); return result

def runs(ids):
    bounds=np.r_[0,np.flatnonzero(np.diff(ids)!=1)+1,len(ids)]
    return zip(bounds[:-1],bounds[1:])

def decode(emission,A,pi,ids):
    pred=np.empty(len(ids),dtype=int)
    for lo,hi in runs(ids):
        score=np.log(pi)+emission[lo]; back=[]
        for row in emission[lo+1:hi]:
            z=score[:,None]+np.log(A); b=z.argmax(0)
            back.append(b);score=z[b,np.arange(5)]+row
        path=[int(score.argmax())]
        for b in back[::-1]:path.append(int(b[path[-1]]))
        pred[lo:hi]=path[::-1]
    return pred

def main():
    split=json.loads((p.WORK/'subject_split.json').read_text())
    train=[]; labels=[]; counts=np.ones((5,5)); starts=np.ones(5)
    for i,r in enumerate(split['train']):
        X,y,ids=features(r);train.append(X);labels.append(y)
        adjacent=np.diff(ids)==1;np.add.at(counts,(y[:-1][adjacent],y[1:][adjacent]),1)
        for lo,hi in runs(ids):starts[y[lo]]+=1
        if i%25==0:print('feature train',i,flush=True)
    X=np.concatenate(train);y=np.concatenate(labels)
    scaler=StandardScaler().fit(X);X=scaler.transform(X)
    models=[]
    for c in range(5):
        model=GaussianMixture(n_components=2,covariance_type='diag',reg_covar=1e-3,n_init=1,max_iter=100,random_state=42)
        model.fit(X[y==c]);models.append(model)
        print('fit stage',c,'converged',model.converged_,flush=True)
    prior=(np.bincount(y,minlength=5)+1)/(len(y)+5)
    A=counts/counts.sum(1,keepdims=True);pi=starts/starts.sum()
    joblib.dump(dict(scaler=scaler,models=models,A=A,pi=pi,prior=prior),OUT/'model.joblib')
    truth=[]; outputs=[[],[],[]]; subjects=[]
    for r in split['val']:
        v,t,ids=features(r);v=scaler.transform(v)
        emission=np.column_stack([m.score_samples(v) for m in models])
        lp=emission+np.log(prior);prob=np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
        plain=prob.argmax(1);hmm=decode(emission,A,pi,ids);smoothed=np.empty(len(t),dtype=int)
        for lo,hi in runs(ids):
            for i in range(lo,hi):smoothed[i]=prob[max(lo,i-1):min(hi,i+2)].mean(0).argmax()
        truth.extend(t);subjects.extend([r.get('subject','unknown')]*len(t))
        for dest,pred in zip(outputs,[plain,hmm,smoothed]):dest.extend(pred)
    results=[]
    for name,pred in zip(['GMM independent','GMM-HMM Viterbi','GMM probability mean3 offline'],outputs):
        results.append(dict(name=name,validation=p.metrics(truth,pred)))
    p.save_json(OUT/'comparison.json',dict(results=results,protocol='Train-only scaler/GMM/priors/transitions; frozen validation only; no test access',features=15,alpha_band=[8,12],components=2,covariance='diag',future_context='HMM full valid night run; mean3 includes one future epoch',sources=['https://www.kaggle.com/code/chinhde/gmm-hmm-new-method','https://www.kaggle.com/code/chinhde/gmm-hmm-sleep-staging']))
    np.savez_compressed(OUT/'validation_predictions.npz',truth=truth,predictions=outputs,subjects=subjects)
    print(json.dumps(results),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
