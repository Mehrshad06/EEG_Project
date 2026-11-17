"""Bounded feature study: train-only feature selection; frozen subject validation.
No test access. This is a development sweep, not nested-CV performance.
"""
from pathlib import Path
import sys,json,time,gc,warnings
sys.path.insert(0,str(Path(__file__).parent/'optional_deps'))
import numpy as np
import pywt,antropy as ant,joblib
from scipy.signal import resample_poly
from sklearn.preprocessing import StandardScaler,KBinsDiscretizer
from sklearn.metrics import mutual_info_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import train_test_split
from boruta import BorutaPy
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
import sleep_pipeline as p
from benchmark_rich_classical import record_features

OUT=p.WORK/'runs/feature_research_20261116';OUT.mkdir(exist_ok=True)
BASE_NAMES=['log_std','skew','kurtosis','line_length','hjorth_mobility','hjorth_complexity','zero_cross','outlier_fraction','log_total_power','spectral_entropy','median_freq','edge95','centroid']+[f'{q}_{band}' for band in ['delta','theta','sigma','beta','highbeta'] for q in ['logpower','relativepower']]+['alpha_logabs','alpha_logrel','alpha_theta_logratio']
WAVE_NAMES=[f'db4_{component}_{measure}' for component in ['A5','D5','D4','D3','D2','D1'] for measure in ['logenergy','relative_energy','entropy','mobility']]
NONLIN_NAMES=['higuchi_fd_25Hz','permutation_entropy_25Hz','katz_fd_25Hz','petrosian_fd_25Hz','svd_entropy_25Hz']
NAMES=BASE_NAMES+WAVE_NAMES+NONLIN_NAMES

def feature_record(record):
    stem=Path(record['path']).stem; dest=OUT/'features'/f'{stem}.npz';dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        with np.load(dest) as z:return z['X'],z['y'],z['ids']
    base,y,indices=record_features(record)
    source=p.CACHE/stem; raw=np.load(source/'x.npy',mmap_mode='r');epoch=np.load(source/'epoch.npy')
    waves=[];nonlinear=[]
    for start in range(0,len(indices),128):
        z=np.asarray(raw[indices[start:start+128]],dtype='float64')
        coeff=pywt.wavedec(z,'db4',level=5,axis=-1,mode='symmetric')
        energies=np.stack([(c*c).mean(-1) for c in coeff],axis=1)+1e-12
        # Energy uses sum(c^2), avoiding a coefficient-length bias.
        sums=np.stack([(c*c).sum(-1) for c in coeff],axis=1)+1e-12
        total=sums.sum(1);cols=[]
        for i,c in enumerate(coeff):
            q=c*c+1e-12;q/=q.sum(-1,keepdims=True)
            cols.extend([np.log(energies[:,i]),sums[:,i]/total,-(q*np.log(q)).sum(-1)/np.log(c.shape[-1]),np.diff(c,axis=-1).std(-1)/(c.std(-1)+1e-12)])
        waves.append(np.stack(cols,axis=1))
        low=resample_poly(z,1,4,axis=-1)
        for row in low:
            nonlinear.append([ant.higuchi_fd(row,kmax=8),ant.perm_entropy(row,order=3,delay=1,normalize=True),ant.katz_fd(row),ant.petrosian_fd(row),ant.svd_entropy(row,order=3,delay=1,normalize=True)])
    X=np.column_stack([base,np.concatenate(waves),np.asarray(nonlinear)]).astype('float32')
    assert X.shape[1]==len(NAMES) and np.isfinite(X).all()
    ids=epoch[indices];np.savez_compressed(dest,X=X,y=y,ids=ids);return X,y,ids

def collect(records):
    xs=[];ys=[]
    for i,r in enumerate(records):
        x,y,_=feature_record(r);xs.append(x);ys.append(y)
        if i%25==0:print('features',i,'/',len(records),flush=True)
    return np.concatenate(xs),np.concatenate(ys)

def select(X,y,names,method):
    if method=='none':return np.arange(X.shape[1]),{}
    indices=np.arange(len(y))
    if len(y)>20000:indices,_=train_test_split(indices,train_size=20000,random_state=42,stratify=y)
    xx=X[indices];yy=y[indices]
    if method=='mRMR':
        # Discretized mutual-information difference criterion (not correlation proxy).
        disc=KBinsDiscretizer(n_bins=8,encode='ordinal',strategy='quantile',subsample=None).fit_transform(xx).astype(int)
        relevance=np.array([mutual_info_score(yy,disc[:,j]) for j in range(disc.shape[1])])
        redundancy=np.array([[mutual_info_score(disc[:,i],disc[:,j]) for j in range(disc.shape[1])] for i in range(disc.shape[1])])
        selected=[]
        for _ in range(min(20,X.shape[1])):
            score=relevance-(redundancy[:,selected].mean(1) if selected else 0);score[selected]=-np.inf;selected.append(int(score.argmax()))
        return np.array(selected),{'criterion':'MI relevance minus mean MI redundancy; 8 train-quantile bins','train_selection_epochs':len(indices)}
    forest=RandomForestClassifier(n_estimators=100,max_depth=5,n_jobs=2,class_weight='balanced',random_state=42)
    bor=BorutaPy(forest,n_estimators=100,max_iter=25,random_state=42,verbose=0)
    bor.fit(xx.astype('float64'),yy)
    selected=np.flatnonzero(bor.support_)
    # Do not silently replace Boruta with another selector.
    return selected,{'confirmed':selected.tolist(),'tentative':np.flatnonzero(bor.support_weak_).tolist(),'rank':bor.ranking_.tolist(),'max_iter':25,'train_selection_epochs':len(indices)}

def main():
    split=json.loads((p.WORK/'subject_split.json').read_text());X,y=collect(split['train']);V,t=collect(split['val'])
    p.save_json(OUT/'feature_dictionary.json',dict(names=NAMES,wavelet='db4 level5 symmetric; approximate bands A5<1.56/D5 1.56-3.125/D4 3.125-6.25/D3 6.25-12.5/D2 12.5-25/D1 25-50 Hz',nonlinear='computed after anti-aliased downsampling from100 to25Hz; not raw100Hz complexity'))
    groups={'base':np.arange(26),'base_wavelet':np.arange(50),'base_nonlinear':np.r_[np.arange(26),np.arange(50,55)],'all':np.arange(55)}
    p.save_json(OUT/'protocol.json',dict(seed=42,groups={key:val.tolist() for key,val in groups.items()},selectors=['none','mRMR','Boruta'],classifiers=['RandomForest200','XGBoost250','LinearSVM'],train_subjects=64,val_subjects=16,test_access=False,selection_fit='training only; fixed budgets; no validation hyperparameter search',cpu_threads=2))
    results=[]
    for group,cols in groups.items():
        for selection in ['none','mRMR','Boruta']:
            selectorfile=OUT/f'{group}_{selection}_selection.json'
            if selectorfile.exists():selected=np.array(json.loads(selectorfile.read_text())['selected'],dtype=int)
            else:
                relative,info=select(X[:,cols],y,[NAMES[c] for c in cols],selection);selected=cols[relative]
                p.save_json(selectorfile,dict(selected=selected.tolist(),names=[NAMES[i] for i in selected],details=info,test_access=False))
            if not len(selected):
                print('SKIP Boruta: no confirmed features',group,flush=True);continue
            for method in ['RandomForest','XGBoost','LinearSVM']:
                name=f'{group}_{selection}_{method}';run=OUT/name;run.mkdir(exist_ok=True)
                if (run/'complete.json').exists():results.append(json.loads((run/'complete.json').read_text()));continue
                start=time.time()
                if method=='RandomForest':model=RandomForestClassifier(n_estimators=200,min_samples_leaf=5,max_features='sqrt',bootstrap=True,max_samples=.7,class_weight='balanced',n_jobs=2,random_state=42)
                elif method=='XGBoost':model=XGBClassifier(n_estimators=250,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.8,tree_method='hist',device='cpu',n_jobs=2,random_state=42,eval_metric='mlogloss')
                else:model=make_pipeline(StandardScaler(),LinearSVC(C=1,class_weight='balanced',dual='auto',max_iter=5000,random_state=42))
                kwargs={'sample_weight':compute_sample_weight('balanced',y)} if method=='XGBoost' else {}
                model.fit(X[:,selected],y,**kwargs);pred=model.predict(V[:,selected]);score=p.metrics(t,pred)
                joblib.dump(model,run/'model.joblib');np.savez_compressed(run/'validation_predictions.npz',truth=t,pred=pred)
                row=dict(name=name,group=group,selection=selection,method=method,features=len(selected),selected=selected.tolist(),validation=score,seconds=time.time()-start,test_access=False)
                p.save_json(run/'complete.json',row);results.append(row);p.save_json(OUT/'comparison.json',results)
                print(name,'F1',round(score['macro_f1'],4),'seconds',round(row['seconds'],1),flush=True)
                del model;gc.collect()
    p.save_json(OUT/'comparison.json',results);p.save_json(OUT/'complete.json',dict(models=len(results),test_access=False));print('FEATURE STUDY COMPLETE',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
