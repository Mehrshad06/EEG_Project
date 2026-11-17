from pathlib import Path
import json, os, random, hashlib, gc, time, platform
import numpy as np
import scipy
from scipy.signal import welch, resample_poly
import pyedflib
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
import matplotlib.pyplot as plt

# %% Configuration
ROOT = Path(r'C:\Me\EEG_Project')
SOURCE = ROOT/'mehrshad/data/sleep_edf/archive/sleep-edf-database-expanded-1.0.0'
WORK = ROOT/'mehrshad/sleep_staging'
CACHE = WORK/'cache_v1'
RUN = WORK/'runs/alpha_lstm_seed42'
CFG = dict(seed=42, channel='EEG Fpz-Cz', fs=100, epoch_seconds=30,
           sequence=10, batch_size=8, epochs=60, patience=10, lr=1e-4,
           alpha=True, width=64, lstm=128, workers=0)
NAMES = ['W','N1','N2','N3','REM']
LABELS = {'Sleep stage W':0,'Sleep stage 1':1,'Sleep stage 2':2,
          'Sleep stage 3':3,'Sleep stage 4':3,'Sleep stage R':4}
def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    os.replace(tmp,path)
def seed_all():
    random.seed(CFG['seed']); np.random.seed(CFG['seed']); torch.manual_seed(CFG['seed'])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(CFG['seed'])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
def annotations(path):
    try:
        with pyedflib.EdfReader(str(path)) as r:
            o,d,s=r.readAnnotations()
    except OSError:
        # Legacy EDF+ recording headers sometimes fail strict pyedflib validation.
        raw=path.read_bytes(); header=int(raw[184:192]); o=[];d=[];s=[]
        for tal in raw[header:].split(b'\x00'):
            fields=tal.split(b'\x14'); stamp=fields[0].split(b'\x15')
            if len(stamp)!=2:continue
            for lab in fields[1:]:
                if lab:o.append(float(stamp[0]));d.append(float(stamp[1]));s.append(lab.decode())
    return np.asarray(o),np.asarray(d),np.asarray(s)

# %% Freeze split BEFORE reading waveforms or labels
def make_split():
    pairs=[]
    for p in sorted(SOURCE.rglob('*-PSG.edf')):
        a=list(p.parent.glob(p.name[:6]+'*-Hypnogram.edf'))
        if len(a)!=1:raise ValueError(f'Annotation pairing failed: {p}')
        pairs.append(dict(path=str(p),annotation=str(a[0]),subject=p.name[:5],cohort=p.name[:2]))
    assert len(pairs)>0
    split={'train':[],'val':[],'test':[]}; rng=np.random.default_rng(CFG['seed'])
    # Stratify by SC/ST at subject level; 78+22 -> 62+18 train pool,16+4 test.
    for cohort in ['SC','ST']:
        ids=sorted({r['subject'] for r in pairs if r['cohort']==cohort});rng.shuffle(ids)
        ntest=int(round(.2*len(ids))); pool=ids[ntest:];nval=max(1,int(round(.2*len(pool))))
        groups={'test':set(ids[:ntest]),'val':set(pool[:nval]),'train':set(pool[nval:])}
        for k,group in groups.items():split[k]+=[r for r in pairs if r['subject'] in group]
    sets={k:{r['subject'] for r in v} for k,v in split.items()}
    assert not (sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
    assert len(sets['test'])==20 and len(sets['train']|sets['val'])==80
    frozen=WORK/'subject_split.json'
    if frozen.exists():assert json.loads(frozen.read_text())==split,'Existing split differs; use a new experiment folder.'
    else:save_json(frozen,split)
    print({k:dict(subjects=len(sets[k]),recordings=len(split[k])) for k in split})
    return split

# %% Bounded-memory per-record preprocessing, no concatenation of people/nights
def alpha_features(x):
    f,p=welch(x,fs=100,window='hamming',nperseg=200,noverlap=100,axis=-1)
    def bp(lo,hi):
        m=(f>=lo)&(f<=hi);return np.trapezoid(p[:,m],f[m],axis=-1)
    a=bp(8,12); total=bp(.5,40);theta=bp(4,8)
    return np.stack([np.log10(a+1e-10),np.log10((a+1e-10)/(total+1e-10)),
                     np.log10((a+1e-10)/(theta+1e-10))],axis=1).astype('float32')
def prepare(record):
    p=Path(record['path']);a=Path(record['annotation'])
    folder=CACHE/p.stem
    signature=dict(version=1,channel=CFG['channel'],psg_sha=hashlib.sha256(p.read_bytes()).hexdigest(),
                   ann_sha=hashlib.sha256(a.read_bytes()).hexdigest())
    if (folder/'complete.json').exists():
        assert json.loads((folder/'complete.json').read_text())==signature
        return folder
    folder.mkdir(parents=True,exist_ok=True)
    o,d,s=annotations(a)
    with pyedflib.EdfReader(str(p)) as r:
        i=r.getSignalLabels().index(CFG['channel']);fs=r.getSampleFrequency(i)
        assert fs==100, 'Resampling policy must be explicit for another sampling rate.'
        x=r.readSignal(i).astype('float32')
    n=len(x)//3000;x=x[:n*3000].reshape(n,3000);y=np.full(n,-1,dtype='int64')
    for onset,duration,label in zip(o,d,s):
        if label in LABELS:
            lo=max(0,int(np.ceil(onset/30)));hi=min(n,int(np.floor((onset+duration)/30)))
            y[lo:hi]=LABELS[label]
    sleep=np.flatnonzero(y>0)
    if not len(sleep):raise ValueError('No sleep annotations: '+p.name)
    lo=max(0,int(sleep[0])-60);hi=min(n,int(sleep[-1])+61)
    x=x[lo:hi].copy();y=y[lo:hi].copy();original=np.arange(lo,hi)
    finite=np.isfinite(x).all(axis=1); y[~finite]=-1;x[~finite]=0
    # Reject flat epochs, not large amplitudes that may be valid N3.
    y[x.std(axis=1)<1e-6]=-1
    features=alpha_features(x)
    for name,v in [('x',x),('y',y),('alpha',features),('epoch',original)]:np.save(folder/(name+'.npy'),v)
    save_json(folder/'complete.json',signature)
    return folder
def training_stats(folders):
    count=np.zeros(5,dtype=np.int64);sum_=np.zeros(3);sq=np.zeros(3);n=0
    for folder in folders:
        y=np.load(folder/'y.npy');a=np.load(folder/'alpha.npy');a=a[y>=0]
        count+=np.bincount(y[y>=0],minlength=5);sum_+=a.sum(0,dtype='float64');sq+=(a.astype('float64')**2).sum(0);n+=len(a)
    assert np.all(count>0)
    mean=sum_/n;std=np.sqrt(np.maximum(sq/n-mean**2,1e-6))
    weights=np.minimum(np.sqrt(count.sum()/(5*count)),3);weights/=weights.mean()
    return dict(mean=mean.tolist(),std=std.tolist(),class_counts=count.tolist(),weights=weights.tolist())
class SleepSequences(Dataset):
    def __init__(self,folders,stats):
        self.files=list(folders);self.stats=stats;self.items=[];self.open={}
        for j,folder in enumerate(self.files):
            y=np.load(folder/'y.npy');valid=y>=0
            starts=np.flatnonzero(valid & ~np.r_[False,valid[:-1]])
            ends=np.flatnonzero(valid & ~np.r_[valid[1:],False])+1
            for start,end in zip(starts,ends):
                for k in range(start,end,CFG['sequence']):self.items.append((j,k,min(k+CFG['sequence'],end)))
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        j,start,end=self.items[index]
        if j not in self.open:self.open[j]=tuple(np.load(self.files[j]/(n+'.npy'),mmap_mode='r') for n in ['x','y','alpha'])
        xx,yy,aa=self.open[j];length=end-start;t=CFG['sequence']
        x=np.zeros((t,3000),np.float32);y=np.full(t,-100,np.int64);a=np.zeros((t,3),np.float32)
        segment=xx[start:end].copy();segment-=segment.mean(axis=1,keepdims=True)
        segment/=np.maximum(segment.std(axis=1,keepdims=True),1e-6) # per epoch, no fitted population parameters
        x[:length]=segment;y[:length]=yy[start:end]
        a[:length]=(aa[start:end]-self.stats['mean'])/self.stats['std']
        return torch.from_numpy(x),torch.from_numpy(a),torch.from_numpy(y)

# %% TinySleepNet-inspired EEG CNN + causal LSTM + explicit alpha features
class SleepNet(nn.Module):
    def __init__(self):
        super().__init__();w=CFG['width'];layers=[]
        for inp,out,k,stride in [(1,w,50,6),(w,w,8,1),(w,w,8,1),(w,w,8,1)]:
            layers += [nn.Conv1d(inp,out,k,stride=stride,padding=k//2,bias=False),(nn.GroupNorm(8,out) if CFG.get('norm','batch')=='group' else nn.BatchNorm1d(out)),nn.ReLU()]
            if inp==1:layers += [nn.MaxPool1d(8,ceil_mode=True),nn.Dropout(.3)]
        layers += [nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Dropout(.3)]
        self.cnn=nn.Sequential(*layers);self.lstm=nn.LSTM(w*8+(3 if CFG['alpha'] else 0),CFG['lstm'],batch_first=True)
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(CFG['lstm'],5))
    def forward(self,x,a):
        b,t,n=x.shape;z=self.cnn(x.reshape(b*t,1,n)).reshape(b,t,-1)
        if CFG['alpha']:z=torch.cat([z,a],dim=-1)
        z,_=self.lstm(z);return self.head(z)
def metrics(y,p):
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=range(5),average='macro',zero_division=0)),
                kappa=float(cohen_kappa_score(y,p,labels=range(5))),per_stage_f1=f1_score(y,p,labels=range(5),average=None,zero_division=0).tolist(),
                confusion=confusion_matrix(y,p,labels=range(5)).tolist(),epochs=len(y))
@torch.no_grad()
def evaluate(model,loader,device):
    model.eval();ys=[];ps=[]
    for x,a,y in loader:
        pred=model(x.to(device),a.to(device)).argmax(-1).cpu().numpy();truth=y.numpy();mask=truth>=0
        ys.extend(truth[mask].tolist());ps.extend(pred[mask].tolist())
    return metrics(ys,ps),np.asarray(ys),np.asarray(ps)
def loader(ds,batch,shuffle=False):
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,pin_memory=torch.cuda.is_available(),drop_last=False)
def fit(train_ds,val_ds,stats):
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'best.pt').exists():raise FileExistsError('Existing run: choose a NEW RUN folder, preserving previous test decisions.')
    save_json(RUN/'config.json',CFG);save_json(RUN/'stats.json',stats)
    save_json(RUN/'split.json',json.loads((WORK/'subject_split.json').read_text()))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');batch=CFG['batch_size']
    # Restart deterministically at smaller batch after CUDA OOM. Never change split.
    while batch>=1:
        seed_all();model=SleepNet().to(device);opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=1e-3)
        scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
        criterion=nn.CrossEntropyLoss(weight=torch.tensor(stats['weights'],device=device,dtype=torch.float32),ignore_index=-100)
        history=[];best=-1;stale=0
        try:
            for epoch in range(CFG['epochs']):
                model.train();loss_sum=0;steps=0
                for x,a,y in loader(train_ds,batch,True):
                    x,a,y=x.to(device),a.to(device),y.to(device);opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                        logits=model(x,a);loss=criterion(logits.reshape(-1,5),y.reshape(-1))
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss; run stopped, no results claimed.')
                    scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),5)
                    scaler.step(opt);scaler.update();loss_sum+=loss.item();steps+=1
                val,_,_=evaluate(model,loader(val_ds,batch),device)
                history.append(dict(epoch=epoch+1,train_loss=loss_sum/max(steps,1),validation=val))
                print(f'Epoch {epoch+1}: loss={history[-1]["train_loss"]:.4f}, val macroF1={val["macro_f1"]:.4f}',flush=True)
                if val['macro_f1']>best:
                    best=val['macro_f1'];stale=0
                    ckpt=dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},config=CFG,stats=stats,epoch=epoch+1,batch=batch)
                    torch.save(ckpt,RUN/'best.tmp');os.replace(RUN/'best.tmp',RUN/'best.pt')
                else:stale+=1
                save_json(RUN/'history.json',history)
                if stale>=CFG['patience']:break
            return RUN/'best.pt'
        except torch.cuda.OutOfMemoryError:
            del model,opt,scaler;gc.collect();torch.cuda.empty_cache();batch//=2
            print('CUDA OOM: restarting training with batch',batch,flush=True)
    raise RuntimeError('Insufficient VRAM even at batch 1. Reduce width or sequence in a new run.')

# %% Separate EOEC diagnostic, never generates sleep labels
def eoec_diagnostic():
    path=ROOT/'Ostad/Raw EEG Data.txt';before=hashlib.sha256(path.read_bytes()).hexdigest()
    x=np.loadtxt(path,skiprows=1);assert x.shape[1]==6
    from scipy.signal import find_peaks
    peaks=find_peaks(x[:,5],distance=12000)[0][-4:];assert len(peaks)==4
    powers=[]
    for p in peaks:
        start=p-14999;assert start>=0
        v=x[start:p+1,3];v=resample_poly(v,1,5) # 500 Hz assumed ->100 Hz
        f,px=welch(v,fs=100,nperseg=200,noverlap=100,window='hamming')
        m=(f>=8)&(f<=12);powers.append(float(np.trapezoid(px[m],f[m])))
    report=dict(assumed_fs=500,channel='EARL',labels='EC/EO/EC/EO assumed, unverified',
                alpha_power=powers,ratio_odd_even=float(np.mean(powers[::2])/np.mean(powers[1::2])),source_sha256=before,
                purpose='Acquisition alpha diagnostic only. No sleep labels, no model training.')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    save_json(WORK/'eoec_diagnostic.json',report)
    plt.bar(['Trial1','Trial2','Trial3','Trial4'],powers);plt.ylabel('Alpha power (unknown file units squared)');plt.title('EOEC raw alpha — condition labels assumed');plt.show()
    return report
