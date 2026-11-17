from pathlib import Path
import json,time,joblib
import numpy as np
from scipy.signal import welch
from sklearn.ensemble import ExtraTreesClassifier
import sleep_pipeline as p
BASE=p.WORK/'runs/comprehensive_20261115';OUT=BASE/'rich_classical';OUT.mkdir(exist_ok=True)
def record_features(record):
 f=p.CACHE/Path(record['path']).stem;x=np.load(f/'x.npy',mmap_mode='r');y=np.load(f/'y.npy');alpha=np.load(f/'alpha.npy');xs=[];ids=[]
 for start in range(0,len(y),256):
  valid=y[start:start+256]>=0;z=np.asarray(x[start:start+256][valid],dtype='float64');ind=np.arange(start,min(start+256,len(y)))[valid]
  if not len(z):continue
  centered=z-z.mean(1,keepdims=True);sd=centered.std(1)+1e-8;d=np.diff(centered,axis=1);dd=np.diff(d,axis=1);mob=d.std(1)/sd;comp=(dd.std(1)/(d.std(1)+1e-8))/(mob+1e-8)
  f,px=welch(z,fs=100,nperseg=200,noverlap=100,window='hamming',axis=1);m=(f>=.5)&(f<=45);q=px[:,m];ff=f[m];total=np.trapezoid(q,ff,axis=1)+1e-8;norm=q/(q.sum(1,keepdims=True)+1e-12);cum=np.cumsum(norm,axis=1)
  cols=[np.log10(sd),np.mean((centered/sd[:,None])**3,axis=1),np.mean((centered/sd[:,None])**4,axis=1),np.mean(np.abs(d),axis=1),mob,comp,np.mean(np.signbit(centered[:,1:])!=np.signbit(centered[:,:-1]),axis=1),np.mean(np.abs(centered/sd[:,None])>3,axis=1),np.log10(total),-(norm*np.log(norm+1e-12)).sum(1),ff[np.argmax(cum>=.5,axis=1)],ff[np.argmax(cum>=.95,axis=1)],(norm*ff).sum(1)]
  for lo,hi in [(.5,4),(4,8),(12,16),(16,30),(30,45)]:
   mask=(f>=lo)&(f<=hi);power=np.trapezoid(px[:,mask],f[mask],axis=1)+1e-10;cols.extend([np.log10(power),power/total])
  v=np.stack(cols,axis=1);xs.append(np.column_stack([v,alpha[ind]]).astype('float32'));ids.extend(ind.tolist())
 return np.concatenate(xs),y[np.asarray(ids)],np.asarray(ids)
def collect(records):
 xx=[];yy=[]
 for r in records:
  x,y,_=record_features(r);xx.append(x);yy.append(y)
 return np.concatenate(xx),np.concatenate(yy)
def transitions(records):
 counts=np.ones((5,5),dtype=float)
 for r in records:
  f=p.CACHE/Path(r['path']).stem;y=np.load(f/'y.npy');valid=(y[:-1]>=0)&(y[1:]>=0);np.add.at(counts,(y[:-1][valid],y[1:][valid]),1)
 return counts/counts.sum(1,keepdims=True)
def smooth(prob,T,ids,weight=.5):
 pred=np.empty(len(prob),dtype=int);breaks=np.r_[0,np.flatnonzero(np.diff(ids)!=1)+1,len(ids)]
 for lo,hi in zip(breaks[:-1],breaks[1:]):
  emission=np.log(np.maximum(prob[lo:hi],1e-10));score=emission[0];back=[]
  for i in range(1,len(emission)):
   z=score[:,None]+weight*np.log(T);b=z.argmax(0);back.append(b);score=z[b,np.arange(5)]+emission[i]
  states=[int(score.argmax())]
  for b in back[::-1]:states.append(int(b[states[-1]]))
  pred[lo:hi]=states[::-1]
 return pred
if __name__=='__main__':
 split=json.loads((p.WORK/'subject_split.json').read_text());X,y=collect(split['train']);T=transitions(split['train']);p.save_json(OUT/'transition.json',T.tolist());results=[]
 for alpha in [False,True]:
  name='ExtraTreesRich_'+('alpha' if alpha else 'noalpha');path=OUT/(name+'.joblib');n=X.shape[1] if alpha else X.shape[1]-3
  if path.exists():model=joblib.load(path)
  else:
   model=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=10,bootstrap=True,max_samples=.7,max_features='sqrt',class_weight='balanced',n_jobs=2,random_state=42);model.fit(X[:,:n],y);joblib.dump(model,path)
  truth=[];pred=[];smoothed=[]
  for r in split['val']:
   v,t,ids=record_features(r);prob=model.predict_proba(v[:,:n]);truth.extend(t.tolist());pred.extend(prob.argmax(1).tolist());smoothed.extend(smooth(prob,T,ids).tolist())
  for suffix,pr in [('',pred),('_Viterbi',smoothed)]:results.append(dict(name=name+suffix,alpha=alpha,validation=p.metrics(truth,pr),features=n,transition_weight=.5 if suffix else 0))
  p.save_json(OUT/'comparison.json',results);print(name,results[-2]['validation']['macro_f1'],'Viterbi',results[-1]['validation']['macro_f1'],flush=True)
 print('Rich classical fit complete. Train-only transitions; test not read.',flush=True)
