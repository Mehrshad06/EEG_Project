"""Frozen raw/spectral encoders + learned multiview temporal refinement.
Independent research adaptation inspired by hierarchical/multiview sleep literature;
not a reproduction of SleepLT, DistillSleep or a claim of architectural novelty.
"""
from pathlib import Path
import json,time,gc,hashlib,os,math
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
import sleep_pipeline as p
from benchmark_models import Architecture
from feature_research import feature_record
OUT=p.WORK/'runs/fusion_research_20261116';OUT.mkdir(exist_ok=True)
BASE=p.WORK/'runs/comprehensive_20261115'
CONFIGS={'embedding_gru20':dict(sequence=20,mode='gru',alpha=True),'gated_transformer40':dict(sequence=40,mode='transformer',alpha=True),'gated_transformer40_noalpha':dict(sequence=40,mode='transformer',alpha=False),'boundary_gru20':dict(sequence=20,mode='gru_boundary',alpha=True,boundary_loss_weight=.1)}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

@torch.no_grad()
def extract(records):
    raw=Architecture('ours',True).cuda();raw.load_state_dict(torch.load(BASE/'ours_alpha/best.pt',map_location='cpu',weights_only=False)['model']);raw.eval()
    spec=Architecture('spectral_gru',True).cuda();spec.load_state_dict(torch.load(BASE/'spectral_gru_alpha/best.pt',map_location='cpu',weights_only=False)['model']);spec.eval()
    for i,r in enumerate(records):
        stem=Path(r['path']).stem;dest=OUT/'embeddings'/stem;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'complete.json').exists():continue
        source=p.CACHE/stem;yy=np.load(source/'y.npy');valid=np.flatnonzero(yy>=0);x=np.load(source/'x.npy',mmap_mode='r');f,y,ids=feature_record(r);assert np.array_equal(y,yy[valid])
        parts=[]
        for start in range(0,len(valid),128):
            z=np.array(x[valid[start:start+128]],copy=True);z=(z-z.mean(1,keepdims=True))/np.maximum(z.std(1,keepdims=True),1e-6);z=torch.from_numpy(z).float().cuda()
            a=raw.own.cnn(z[:,None,:])
            st=torch.stft(z,n_fft=200,hop_length=100,win_length=200,window=spec.window,return_complex=True)
            v=torch.log1p(st[:,1:81].abs().square()).transpose(1,2);v,_=spec.frame(v);v=(v*spec.att(v).softmax(1)).sum(1)
            parts.append(torch.cat([a,v],-1).cpu().numpy())
        embed=np.column_stack([np.concatenate(parts),f]).astype('float32');assert embed.shape==(len(y),695)
        np.save(dest/'x.npy',embed);np.save(dest/'y.npy',y);np.save(dest/'ids.npy',ids);p.save_json(dest/'complete.json',dict(epochs=len(y),features=695))
        if i%25==0:print('fusion embeddings',i,'/',len(records),flush=True)
    del raw,spec;gc.collect();torch.cuda.empty_cache()

def fit_stats(records):
    total=np.zeros(695);squares=np.zeros(695);n=0
    for r in records:
        z=np.load(OUT/'embeddings'/Path(r['path']).stem/'x.npy',mmap_mode='r');total+=z.sum(0,dtype=np.float64);squares+=(np.asarray(z,dtype=np.float64)**2).sum(0);n+=len(z)
    mean=total/n;std=np.sqrt(np.maximum(squares/n-mean**2,1e-8));return dict(mean=mean.tolist(),std=std.tolist(),n=n)

class Sequences(Dataset):
    def __init__(self,records,stats,sequence):
        self.items=[];self.arrays={};self.seq=sequence;self.mean=np.array(stats['mean'],dtype='float32');self.std=np.array(stats['std'],dtype='float32')
        for r in records:
            stem=Path(r['path']).stem;folder=OUT/'embeddings'/stem;y=np.load(folder/'y.npy');ids=np.load(folder/'ids.npy');self.arrays[stem]=(np.load(folder/'x.npy',mmap_mode='r'),y)
            edges=np.r_[0,np.flatnonzero(np.diff(ids)!=1)+1,len(ids)]
            for lo,hi in zip(edges[:-1],edges[1:]):
                for a in range(lo,hi,sequence):self.items.append((stem,a,min(a+sequence,hi)))
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        stem,a,b=self.items[index];xx,yy=self.arrays[stem];x=np.zeros((self.seq,695),dtype='float32');y=np.full(self.seq,-100,dtype='int64');x[:b-a]=(xx[a:b]-self.mean)/self.std;y[:b-a]=yy[a:b]
        return torch.from_numpy(x),torch.from_numpy(y)

class Fusion(nn.Module):
    def __init__(self,mode,alpha=True):
        super().__init__();self.mode=mode;self.alpha=alpha
        if mode.startswith('gru'):
            self.project=nn.Sequential(nn.Linear(695,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.3));self.rnn=nn.GRU(128,96,bidirectional=True,batch_first=True);self.head=nn.Linear(192,5)
            if mode=='gru_boundary':self.boundary=nn.Linear(192,1)
        else:
            self.raw=nn.Sequential(nn.Linear(512,96),nn.LayerNorm(96),nn.GELU());self.spec=nn.Sequential(nn.Linear(128,96),nn.LayerNorm(96),nn.GELU());self.hand=nn.Sequential(nn.Linear(55,96),nn.LayerNorm(96),nn.GELU())
            self.gate=nn.Sequential(nn.Linear(288,48),nn.GELU(),nn.Linear(48,3));layer=nn.TransformerEncoderLayer(96,4,192,.2,batch_first=True,norm_first=True,activation='gelu');self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False);self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,5))
        self.drop=nn.Dropout(.2)
    def forward(self,x,mask):
        if not self.alpha:
            x=x.clone();x[:,:,640+23:640+26]=0 # only three explicit alpha features; wavelets still contain this frequency content
        if self.mode.startswith('gru'):
            z=self.project(x);lengths=(~mask).sum(1).cpu();z=nn.utils.rnn.pack_padded_sequence(z,lengths,batch_first=True,enforce_sorted=False);z,_=self.rnn(z);z=nn.utils.rnn.pad_packed_sequence(z,batch_first=True,total_length=x.shape[1])[0]
        else:
            parts=[self.raw(x[:,:,:512]),self.spec(x[:,:,512:640]),self.hand(x[:,:,640:])];w=self.gate(torch.cat(parts,-1)).softmax(-1);z=sum(part*w[:,:,i:i+1] for i,part in enumerate(parts))
            pos=torch.arange(x.shape[1],device=x.device)[:,None];freq=torch.exp(torch.arange(0,96,2,device=x.device)*(-math.log(10000)/96));pe=torch.zeros(x.shape[1],96,device=x.device);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq);z=self.encoder(self.drop(z+pe),src_key_padding_mask=mask)
        if self.mode=='gru_boundary':self.boundary_logits=self.boundary(z).squeeze(-1)
        return self.head(self.drop(z))

@torch.no_grad()
def predict(model,ds):
    model.eval();truth=[];prob=[]
    for x,y in DataLoader(ds,batch_size=64,num_workers=0):
        mask=y<0;z=model(x.cuda(),mask.cuda()).softmax(-1).cpu().numpy();truth.extend(y.numpy()[~mask.numpy()]);prob.extend(z[~mask.numpy()])
    return np.asarray(truth),np.asarray(prob)

def atomic(obj,path):
    temp=path.with_suffix('.tmp');torch.save(obj,temp);os.replace(temp,path)

def train(name,cfg,split,stats,seed=42):
    run=OUT/name;run.mkdir(exist_ok=True)
    if (run/'complete.json').exists():return json.loads((run/'complete.json').read_text())
    p.seed_all();torch.manual_seed(seed);np.random.seed(seed);model=Fusion(cfg['mode'],cfg['alpha']).cuda();opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=2,factor=.5)
    train=Sequences(split['train'],stats,cfg['sequence']);val=Sequences(split['val'],stats,cfg['sequence']);weights=np.asarray(json.loads((BASE/'ours_alpha/card.json').read_text())['stats']['weights']);criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,device='cuda',dtype=torch.float32),ignore_index=-100)
    best=-1;stale=0;history=[];start=0
    if (run/'last.pt').exists():
        ck=torch.load(run/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);scheduler.load_state_dict(ck['scheduler']);history=ck['history'];start=len(history);best=ck['best'];stale=ck['stale'];torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    p.save_json(run/'card.json',dict(config=cfg,seed=seed,max_epochs=32,patience=6,stats=stats,frozen_encoders=True,test_access=False,parameters=sum(q.numel() for q in model.parameters())))
    for ep in range(start,32):
        model.train();losses=[];t0=time.time()
        for x,y in DataLoader(train,batch_size=64,shuffle=True,num_workers=0):
            x,y=x.cuda(),y.cuda();opt.zero_grad(set_to_none=True);z=model(x,y<0);loss=criterion(z.reshape(-1,5),y.reshape(-1))
            if cfg['mode']=='gru_boundary':
                valid=(y[:,1:]>=0)&(y[:,:-1]>=0);target=(y[:,1:]!=y[:,:-1]).float()
                if valid.any():loss=loss+cfg['boundary_loss_weight']*nn.functional.binary_cross_entropy_with_logits(model.boundary_logits[:,1:][valid],target[valid])
            if not torch.isfinite(loss):raise FloatingPointError(name)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(loss.item())
        truth,prob=predict(model,val);metrics=p.metrics(truth,prob.argmax(1));scheduler.step(metrics['macro_f1']);history.append(dict(epoch=ep+1,loss=float(np.mean(losses)),validation=metrics,seconds=time.time()-t0))
        if metrics['macro_f1']>best:
            best=metrics['macro_f1'];stale=0;atomic(dict(model=model.state_dict(),config=cfg,stats=stats),run/'best.pt');np.savez_compressed(run/'validation_predictions.npz',truth=truth,prob=prob)
        else:stale+=1
        atomic(dict(model=model.state_dict(),opt=opt.state_dict(),scheduler=scheduler.state_dict(),history=history,best=best,stale=stale,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),run/'last.pt');p.save_json(run/'history.json',history);print(name,'epoch',ep+1,'F1',round(metrics['macro_f1'],4),'s',round(time.time()-t0,1),flush=True)
        if stale>=6:break
    row=dict(name=name,config=cfg,seed=seed,epochs=len(history),validation=max(history,key=lambda r:r['validation']['macro_f1'])['validation'],training_seconds=sum(r['seconds'] for r in history));p.save_json(run/'complete.json',row)
    del model,opt;gc.collect();torch.cuda.empty_cache();return row

def main():
    # Frozen-encoder refinement has a small, explicitly capped allocator.
    # It may overlap independent seed repeats; it never changes their budgets.
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2)
    split=json.loads((p.WORK/'subject_split.json').read_text());p.save_json(OUT/'protocol.json',dict(configs=CONFIGS,seed=42,test_access=False,encoders={name:sha(BASE/name/'best.pt') for name in ['ours_alpha','spectral_gru_alpha']},scope='Train/validation development; frozen encoder selection used this validation; not new independent evidence'))
    assert all((p.WORK/'runs/feature_research_20261116/features'/(Path(r['path']).stem+'.npz')).exists() for r in split['train']+split['val'])
    extract(split['train']+split['val']);stats=fit_stats(split['train']);p.save_json(OUT/'stats.json',stats);rows=[]
    for name,cfg in CONFIGS.items():rows.append(train(name,cfg,split,stats));p.save_json(OUT/'comparison.json',rows)
    p.save_json(OUT/'complete.json',dict(models=len(rows),test_access=False));print('FUSION DEVELOPMENT COMPLETE',flush=True)

if __name__=='__main__':main()
