"""Leakage-controlled local TF-KDNet adaptation: paired signals, subject splits.
Adaptation rather than SSC-SleepNet replication. No Colab, account or auto-download code.
"""
from pathlib import Path
import os,json,hashlib,random,gc,time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score,confusion_matrix
import pyedflib
from provided_architecture import MultimodalTFTeacher,TFKDStudentNet
WORK=Path(__file__).resolve().parent
PROJECT=WORK.parents[2]
OLD=PROJECT/'mehrshad/sleep_staging'
CACHE=WORK/'cache'
NAMES=['W','N1','N2','N3','REM']

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8');os.replace(tmp,path)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value);torch.set_num_threads(3);torch.backends.cudnn.benchmark=False
def metrics(y,pred):
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=range(5),average='macro',zero_division=0)),kappa=float(cohen_kappa_score(y,pred)),per_stage_f1=f1_score(y,pred,labels=range(5),average=None,zero_division=0).tolist(),confusion=confusion_matrix(y,pred,labels=range(5)).tolist(),epochs=len(y))
def inventory():
    source=PROJECT/'mehrshad/data/sleep_edf/archive/sleep-edf-database-expanded-1.0.0/sleep-cassette'
    rows=[]
    for path in sorted(source.glob('*PSG.edf')):
        sid=path.name[:5]
        if sid.startswith('SC4') and int(sid[3:])<20:
            cache=OLD/'cache_v1'/path.stem
            assert (cache/'complete.json').exists(),path
            rows.append(dict(path=str(path),subject=sid,record=path.stem))
    assert len({r['subject'] for r in rows})==20 and len(rows)==39
    return rows
def make_split():
    file=WORK/'subject_split.json'
    if file.exists():return json.loads(file.read_text())
    rows=inventory();subjects=np.array(sorted({r['subject'] for r in rows}));order=np.random.default_rng(42).permutation(subjects)
    groups={'train':set(order[:12]),'val':set(order[12:16]),'test':set(order[16:])}
    result={key:[r for r in rows if r['subject'] in ids] for key,ids in groups.items()}
    assert not any(groups[a]&groups[b] for a,b in [('train','val'),('train','test'),('val','test')]);save(file,result);return result
def runs(ids):
    edges=np.r_[0,np.flatnonzero(np.diff(ids)!=1)+1,len(ids)]
    return list(zip(edges[:-1],edges[1:]))
def prepare(record):
    dest=CACHE/record['record'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return dest
    old=OLD/'cache_v1'/record['record'];eeg=np.load(old/'x.npy',mmap_mode='r');y=np.load(old/'y.npy');ids=np.load(old/'epoch.npy');path=Path(record['path'])
    with pyedflib.EdfReader(str(path)) as edf:
        ch=edf.getSignalLabels().index('EOG horizontal');assert edf.getSampleFrequency(ch)==100
        unit=edf.getPhysicalDimension(ch).strip();scale={'uV':1.,'µV':1.,'mV':1e3,'V':1e6}[unit]
        # Explicit per-epoch onsets: never compress discarded annotation intervals.
        origin=int(ids[0])*3000;end=(int(ids[-1])+1)*3000;eog=edf.readSignal(ch,start=origin,n=end-origin)*scale
        x=np.empty((len(y),2,3000),dtype='float32');x[:,0]=eeg
        for i,ep in enumerate(ids):x[i,1]=eog[int(ep)*3000-origin:(int(ep)+1)*3000-origin]
    valid=(y>=0)&np.isfinite(x).all((1,2))&(x.std(-1).min(1)>1e-6)
    np.save(dest/'x.npy',x[valid]);np.save(dest/'y.npy',y[valid]);np.save(dest/'ids.npy',ids[valid]);save(dest/'complete.json',dict(source=str(path),source_eeg_cache=record['record'],valid_epochs=int(valid.sum()),invalid_epochs=int((~valid).sum()),eog_units='uV',original_epoch_onsets_preserved=True));return dest
def training_stats(records):
    total=np.zeros(2);sq=np.zeros(2);n=0;counts=np.zeros(5,dtype=int)
    for r in records:
        folder=prepare(r);x=np.load(folder/'x.npy',mmap_mode='r');y=np.load(folder/'y.npy');counts+=np.bincount(y,minlength=5)
        for start in range(0,len(x),128):
            z=np.asarray(x[start:start+128],dtype='float64');total+=z.sum((0,2));sq+=(z*z).sum((0,2));n+=z.shape[0]*3000
    mean=total/n;std=np.sqrt(np.maximum(sq/n-mean**2,1e-8));return dict(mean=mean.tolist(),std=std.tolist(),class_counts=counts.tolist(),class_weights=[1.,2.,1.,1.,1.],fit='train samples only')
class Sequences(Dataset):
    def __init__(self,records,stats,sequence=20):
        self.items=[];self.arrays={};self.sequence=sequence;self.mean=np.asarray(stats['mean'],dtype='float32')[:,None];self.std=np.asarray(stats['std'],dtype='float32')[:,None]
        for r in records:
            f=prepare(r);x=np.load(f/'x.npy',mmap_mode='r');y=np.load(f/'y.npy');ids=np.load(f/'ids.npy');self.arrays[r['record']]=(x,y)
            for lo,hi in runs(ids):
                for start in range(lo,hi,sequence):self.items.append((r['record'],start,min(start+sequence,hi)))
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        rec,start,end=self.items[i];xx,yy=self.arrays[rec];x=np.zeros((self.sequence,2,3000),dtype='float32');y=np.full(self.sequence,-100,dtype='int64');x[:end-start]=(xx[start:end]-self.mean)/self.std;y[:end-start]=yy[start:end]
        return torch.from_numpy(x),torch.from_numpy(y)

class Model(nn.Module):
    def __init__(self,role):
        super().__init__();self.role=role;self.net=MultimodalTFTeacher() if role=='teacher' else TFKDStudentNet()
    def forward(self,x,mask):
        b,t,_,_=x.shape;valid=x[mask];net=self.net
        if self.role=='teacher':features=net.extract_epoch_features(valid,sub_batch_size=32)
        else:features=net.extract_epoch_features(valid[:,0,:].contiguous(),sub_batch_size=32)
        seq=features.new_zeros((b,t,256));seq[mask]=features;lengths=mask.sum(1).cpu();packed=pack_padded_sequence(seq,lengths,batch_first=True,enforce_sorted=False);h,_=net.gru(packed);h=pad_packed_sequence(h,batch_first=True,total_length=t)[0]+seq
        return net.classifier(net.dropout_seq(h)),h
def loss_fn(logits,y,weights,teacher=None,features=None,teacher_features=None,n1_focal=False,contrast=False):
    mask=y>=0;s=logits[mask].float();target=y[mask];ce=nn.functional.cross_entropy(s,target,weight=weights);kd=ce.new_zeros(());feat=kd.clone();focal=kd.clone()
    if teacher is not None:
        temp=3.;tp=nn.functional.softmax(teacher[mask].detach().float()/temp,-1);kd=nn.functional.kl_div(nn.functional.log_softmax(s/temp,-1),tp,reduction='batchmean')*temp**2
        feat=(1-nn.functional.cosine_similarity(features[mask].float(),teacher_features[mask].detach().float(),dim=-1)).mean()
    if n1_focal:
        lp=nn.functional.log_softmax(s,-1);pt=lp.gather(1,target[:,None]).squeeze(1);n1=target==1
        if n1.any():focal=(-((1-pt.exp())**2)*pt*n1).mean()
    cl=ce.new_zeros(())
    if contrast:
        embedding=nn.functional.normalize(features[mask].float(),dim=-1);d=torch.cdist(embedding,embedding);upper=torch.triu(torch.ones_like(d,dtype=torch.bool),diagonal=1);same=target[:,None]==target[None,:];positive=upper&same;negative=upper&~same
        if positive.any():cl=cl+.5*d[positive].square().mean()
        if negative.any():cl=cl+.5*nn.functional.relu(1-d[negative]).square().mean()
    return ce+kd+.5*feat+.5*focal+.1*cl,dict(ce=float(ce.detach()),kd=float(kd.detach()),feature=float(feat.detach()),n1_focal=float(focal.detach()),contrastive=float(cl.detach()))

@torch.no_grad()
def predict(model,records,stats,device='cuda'):
    model.eval();truth=[];prob=[];subjects=[];recordids=[];epochids=[];timings=[]
    mean=np.asarray(stats['mean'],dtype='float32')[:,None];std=np.asarray(stats['std'],dtype='float32')[:,None]
    for r in records:
        f=prepare(r);xx=np.load(f/'x.npy',mmap_mode='r');yy=np.load(f/'y.npy');ids=np.load(f/'ids.npy')
        for lo,hi in runs(ids):
            x=torch.from_numpy(np.array((xx[lo:hi]-mean)/std,copy=True)).unsqueeze(0).to(device);mask=torch.ones((1,hi-lo),dtype=torch.bool,device=device)
            if not timings:
                with torch.autocast(device_type=str(device).split(':')[0],enabled=str(device).startswith('cuda')):model(x,mask)
            if str(device).startswith('cuda'):torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.autocast(device_type=str(device).split(':')[0],enabled=str(device).startswith('cuda')):z,_=model(x,mask)
            if str(device).startswith('cuda'):torch.cuda.synchronize()
            timings.append(time.perf_counter()-start);prob.append(z[0].float().softmax(-1).cpu().numpy());truth.extend(yy[lo:hi]);subjects.extend([r['subject']]*(hi-lo));recordids.extend([r['record']]*(hi-lo));epochids.extend(ids[lo:hi])
    return dict(truth=np.asarray(truth),prob=np.concatenate(prob),subjects=np.asarray(subjects),records=np.asarray(recordids),epoch_ids=np.asarray(epochids),inference_seconds=np.asarray(timings))
