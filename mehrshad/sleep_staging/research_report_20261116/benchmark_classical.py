import json,sys,time
from pathlib import Path
import numpy as np
from scipy.signal import welch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import sleep_pipeline as p
BASE=p.WORK/'runs/comprehensive_20261115'
def features(records):
 chunks=[];labels=[]
 for record in records:
  folder=p.CACHE/Path(record['path']).stem
  x=np.load(folder/'x.npy',mmap_mode='r');y=np.load(folder/'y.npy');aa=np.load(folder/'alpha.npy')
  for start in range(0,len(y),256):
   mask=y[start:start+256]>=0;z=np.asarray(x[start:start+256][mask],dtype='float64');lab=y[start:start+256][mask]
   if not len(lab):continue
   f,px=welch(z,fs=100,nperseg=200,noverlap=100,window='hamming',axis=1)
   bands=[]
   for lo,hi in [(.5,4),(4,8),(12,16),(16,30),(30,45)]:
    m=(f>=lo)&(f<=hi);bands.append(np.log10(np.trapezoid(px[:,m],f[m],axis=1)+1e-10))
   sd=z.std(1);dif=np.diff(z,axis=1);v=np.stack([np.log10(sd+1e-10),np.log10(np.mean(dif**2,axis=1)+1e-10),np.mean(np.abs(dif),axis=1),np.mean(((z-z.mean(1,keepdims=True))/(sd[:,None]+1e-10))**4,axis=1)]+bands,axis=1)
   chunks.append(np.column_stack([v,aa[start:start+256][mask]]).astype('float32'));labels.append(lab)
 return np.concatenate(chunks),np.concatenate(labels)
if __name__=='__main__':
 split=json.loads((p.WORK/'subject_split.json').read_text());X,y=features(split['train']);V,t=features(split['val']);results=[]
 for name in ['ExtraTrees','LogisticRegression']:
  for alpha in [False,True]:
   n=X.shape[1] if alpha else X.shape[1]-3;start=time.time()
   model=ExtraTreesClassifier(n_estimators=200,min_samples_leaf=5,max_features='sqrt',class_weight='balanced',n_jobs=2,random_state=42) if name=='ExtraTrees' else make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=500,random_state=42))
   model.fit(X[:,:n],y);pred=model.predict(V[:,:n]);row=dict(name=name,alpha=alpha,validation=p.metrics(t,pred),seconds=time.time()-start);results.append(row)
   p.save_json(BASE/'classical_comparison.json',results);print(name,alpha,row['validation']['macro_f1'],flush=True)
 print('Classical baselines done, previous test not used')
