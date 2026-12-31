"""Resume-safe EESM23 LOSO, real deep KD, and frozen feature refinement."""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
import argparse
import atexit
import contextlib
import csv
import gc
import hashlib
import json
import random
import shutil
import sys
import time
import msvcrt
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from scipy.special import softmax
from subject_evaluation import calibrate, metrics, aggregate, paired, validate
from night_normalization import MODE as ROBUST_MODE, night_metadata, transform as robust_transform

W=Path(__file__).resolve().parent
ROOT=W.parents[2]
OLD=W.parent/'n1_kd_20261216'
DATA=ROOT/'mehrshad/data/eesm'
sys.path.insert(0,str(OLD))
from groupnorm_adapter import GroupNormModel
import kd_pipeline as locked
sys.path.insert(0,str(W/'n1_screen'))
# The legacy CPU feature loader hides CUDA at import; retain this runner's device visibility.
_cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES')
try:
    from features import compute as dynamic_features
finally:
    if _cuda_visible is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    else:os.environ['CUDA_VISIBLE_DEVICES']=_cuda_visible

SEEDS=[433,434,435]
ARMS=['teacher','student_ce','student_kd']
SUBJECTS=[f'sub-{i:03d}' for i in range(1,11)]
ACTIVE_PRECISION='bf16'
ACTIVE_NORM='global_train'
NIGHT_METADATA={}


def precision_context(device):
    # BF16 retains FP32's exponent range without FP16 loss-scaling overflow.
    return torch.autocast(device_type=device,dtype=torch.bfloat16 if ACTIVE_PRECISION=='bf16' else torch.float16,enabled=device=='cuda' and ACTIVE_PRECISION!='fp32')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(4*1024*1024):h.update(b)
    return h.hexdigest()

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8');os.replace(tmp,path)

def checkpoint(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def arrays(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**obj);os.replace(tmp,path)

def plan():
    # Each person is validation twice, test once, with all nights kept together.
    folds=[]
    for i,test in enumerate(SUBJECTS):
        val=[SUBJECTS[(i+1)%10],SUBJECTS[(i+2)%10]]
        train=[s for s in SUBJECTS if s not in val+[test]]
        assert len(train)==7 and not(set(train)&set(val) or set(train)&{test} or set(val)&{test})
        folds.append(dict(fold=i,train_subjects=train,val_subjects=val,test_subjects=[test]))
    assert all(sum(s in f['val_subjects'] for f in folds)==2 for s in SUBJECTS)
    return folds

class EarModel(GroupNormModel):
    def forward(self,x,mask):
        assert x.ndim==4 and x.shape[2:]==(3,3000)
        chosen=x[:,:,1:3,:] if self.role=='teacher' else x[:,:,:1,:]
        assert chosen.shape[2]==(2 if self.role=='teacher' else 1)
        return super().forward(chosen,mask)

def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)
    torch.set_num_threads(3);torch.backends.cudnn.benchmark=False

def inventory():
    manifest=json.loads((W/'eesm23_prepared.json').read_text())
    assert len(manifest['usable_sessions'])==19
    assert 'sub-006/ses-002' in manifest['quality_exclusions']
    broken=DATA/'ds005178/sub-006/ses-002/eeg/sub-006_ses-002_task-sleep_acq-PSG_eeg.set'
    assert sha(broken)=='4a2273ea6ae8a225f1952a35aa956cf47228163b2481f28f716c0176b84e02f7'
    rows=[]
    for name in manifest['usable_sessions']:
        d=DATA/'processed/ds005178'/name
        qc=json.loads((d/'complete_v4.json').read_text());y=np.load(d/'y.npy')
        assert qc['channels'][0]=='ear RT-LT' and qc['channels'][2]=='EOG right-left'
        rows.append(dict(subject=name.split('/')[0],record=name.replace('/','_'),folder=str(d),epochs=len(y),montage=qc['channels'][1],hashes={n:sha(d/n) for n in ['x.npy','y.npy','ids.npy','complete_v4.json']}))
    assert sum(r['epochs'] for r in rows)==12226 and set(r['subject'] for r in rows)==set(SUBJECTS)
    return rows

def read_record(row,smoke=False):
    d=Path(row['folder']);x=np.load(d/'x.npy',mmap_mode='r');y=np.load(d/'y.npy');ids=np.load(d/'ids.npy')
    if ACTIVE_NORM==ROBUST_MODE:x=robust_transform(x,NIGHT_METADATA[row['record']])
    if smoke:
        # A labeled microfixture covers stage/loss contracts, never research accuracy.
        keep=np.unique(np.r_[np.arange(min(4,len(y))),*[np.flatnonzero(y==k)[:2] for k in range(5)]])
        return np.array(x[keep]),y[keep],ids[keep]
    return x,y,ids

def statistics(rows):
    if ACTIVE_NORM==ROBUST_MODE:
        # Identity after each night's own scaling: no pooled validation/test fit.
        return dict(mean=[0.,0.,0.],std=[1.,1.,1.],mode=ACTIVE_NORM,
                    fit_subjects=sorted(set(r['subject'] for r in rows)),
                    fit_scope='no cross-night waveform statistics; each night scaled independently')
    total=np.zeros(3);square=np.zeros(3);n=0
    for row in rows:
        x=np.load(Path(row['folder'])/'x.npy',mmap_mode='r')
        for i in range(0,len(x),64):
            a=np.asarray(x[i:i+64],float);assert np.isfinite(a).all();total+=a.sum((0,2));square+=(a*a).sum((0,2));n+=len(a)*3000
    mu=total/n;sd=np.sqrt(np.maximum(square/n-mu*mu,1e-8))
    return dict(mean=mu.tolist(),std=sd.tolist(),fit_subjects=sorted(set(r['subject'] for r in rows)),fit_scope='train_only')

def edges(ids):
    a=np.r_[0,np.flatnonzero(np.diff(ids)!=1)+1,len(ids)]
    return list(zip(a[:-1],a[1:]))

class Sequences(torch.utils.data.Dataset):
    def __init__(self,rows,stats,smoke):
        self.data=[];self.index=[];self.mu=np.array(stats['mean'],np.float32)[:,None];self.sd=np.array(stats['std'],np.float32)[:,None]
        for row in rows:
            x,y,ids=read_record(row,smoke);j=len(self.data);self.data.append((x,y))
            for lo,hi in edges(ids):
                for start in range(lo,hi,20):self.index.append((j,start,min(start+20,hi)))
    def __len__(self):return len(self.index)
    def __getitem__(self,i):
        j,lo,hi=self.index[i];a,b=self.data[j];x=np.zeros((20,3,3000),np.float32);y=np.full(20,-100,np.int64)
        x[:hi-lo]=(a[lo:hi]-self.mu)/self.sd;y[:hi-lo]=b[lo:hi]
        return torch.from_numpy(x),torch.from_numpy(y)

@torch.no_grad()
def predict(model,rows,stats,device,smoke):
    model.eval();out={k:[] for k in ['truth','logits','subjects','records','epoch_ids']}
    mu=np.array(stats['mean'],np.float32)[:,None];sd=np.array(stats['std'],np.float32)[:,None]
    for row in rows:
        xx,y,ids=read_record(row,smoke)
        for lo,hi in edges(ids):
            x=torch.from_numpy(np.array((xx[lo:hi]-mu)/sd,copy=True)).unsqueeze(0).to(device)
            mask=torch.ones((1,hi-lo),device=device,dtype=torch.bool)
            with precision_context(device):z,_=model(x,mask)
            out['truth'].extend(y[lo:hi]);out['logits'].extend(z[0].float().cpu().numpy());out['subjects'].extend([row['subject']]*(hi-lo));out['records'].extend([row['record']]*(hi-lo));out['epoch_ids'].extend(ids[lo:hi])
    out={k:np.asarray(v) for k,v in out.items()};validate(out);return out

def train(arm,folder,split,stats,args,device,teacher):
    d=folder/arm;d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists():return json.loads((d/'complete.json').read_text())
    role='teacher' if arm=='teacher' else 'student';seed(20261228+args.fold+(0 if role=='teacher' else 1000))
    model=EarModel(role).to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    # BF16 does not need scaling; explicit FP16 remains available for diagnostics.
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=1e-6);scaler=torch.amp.GradScaler('cuda',init_scale=128.,enabled=device=='cuda' and ACTIVE_PRECISION=='fp16')
    data=Sequences(split['train'],stats,args.smoke_test);history=[];best=-1.;stale=0;start=0
    if (d/'last.pt').exists():
        c=torch.load(d/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);sched.load_state_dict(c['scheduler']);scaler.load_state_dict(c['scaler']);start=c['epoch'];best=c['best'];stale=c['stale'];history=c['history']
        torch.set_rng_state(c['rng']);np.random.set_state(c['numpy_rng']);random.setstate(c['python_rng'])
        if device=='cuda':torch.cuda.set_rng_state_all(c['cuda_rng'])
    for epoch in range(start,args.epochs):
        if stale>=args.patience:break
        model.train();start_time=time.perf_counter();losses=[]
        for step,(x,y) in enumerate(torch.utils.data.DataLoader(data,batch_size=args.batch,shuffle=True,num_workers=0)):
            if args.smoke_test and step>=2:break
            x=x.to(device);y=y.to(device);mask=y>=0;x=x*torch.empty((len(x),1,3,1),device=device).uniform_(.85,1.15)+.05*torch.randn_like(x)
            tz=tf=None
            if arm=='student_kd':
                with torch.no_grad(),precision_context(device):tz,tf=teacher(x,mask)
            opt.zero_grad(set_to_none=True)
            with precision_context(device):
                z,h=model(x,mask);loss,_=locked.loss_fn(z,y,torch.tensor([1,2,1,1,1],device=device,dtype=torch.float32),tz,h,tf)
            assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
        if device=='cuda':torch.cuda.synchronize()
        sched.step();val=predict(model,split['val'],stats,device,args.smoke_test);m=metrics(val['truth'],val['logits']);history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=m,seconds=time.perf_counter()-start_time))
        if m['Macro_F1']>best:
            best=m['Macro_F1'];stale=0;checkpoint(d/'best.pt',dict(model=model.state_dict(),role=role,epoch=epoch+1));arrays(d/'val_predictions.npz',val)
        else:stale+=1
        checkpoint(d/'last.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,best=best,stale=stale,history=history,rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else []))
        write(d/'history.json',history);print(args.fold,arm,epoch+1,round(best,4),flush=True)
    result=dict(arm=arm,best_epoch=max(history,key=lambda r:r['validation']['Macro_F1'])['epoch'],epochs=len(history),seconds=sum(r['seconds'] for r in history));write(d/'complete.json',result)
    del model,opt;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    return result

def load_model(folder,arm,device):
    c=torch.load(folder/arm/'best.pt',map_location='cpu',weights_only=False);m=EarModel(c['role']).to(device);m.load_state_dict(c['model']);m.eval().requires_grad_(False);return m

@torch.no_grad()
def embeddings(model,split,stats,device,smoke):
    parts=[];mu=np.float32(stats['mean'][0]);sd=np.float32(stats['std'][0])
    for group in ['train','val','test']:
        for row in split[group]:
            x,y,ids=read_record(row,smoke);eeg=np.asarray(x[:,0],np.float32)
            tensor=torch.from_numpy((eeg-mu)/sd);features=[]
            for b in tensor.split(32):features.append(model.net.encoder_eeg(b.to(device)).cpu())
            epoch=torch.cat(features);contexts=[]
            for lo,hi in edges(ids):
                seq=epoch[lo:hi].unsqueeze(0).to(device);contexts.append((model.net.gru(seq)[0]+seq)[0].cpu())
            h=torch.cat(contexts);logits=model.net.classifier(h.to(device)).cpu().numpy();delta=np.diff(h.numpy(),axis=0,prepend=h.numpy()[:1]);delta[np.r_[True,np.diff(ids)!=1]]=0
            dyn=dynamic_features(eeg,ids)
            n=min(12,len(ids));np.testing.assert_allclose(dyn[:n],dynamic_features(eeg[:n],ids[:n]),atol=1e-5)
            parts.append(dict(x=np.c_[h.numpy(),delta,dyn].astype('float32'),prior=logits,truth=y,epoch_ids=ids,subjects=np.repeat(row['subject'],len(y)),records=np.repeat(row['record'],len(y)),group=np.repeat(group,len(y))))
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

def refine(d,folder,args,device):
    tr=d['group']=='train';va=d['group']=='val';te=d['group']=='test'
    scaler=StandardScaler().fit(d['x'][tr]);x=scaler.transform(d['x']).clip(-8,8).astype('float32');seeds=SEEDS
    artifacts={};scores={};validation={};target=metrics(d['truth'][va],d['prior'][va])['N1_Recall']
    for arm in ['kd_raw','kd_control','kd_alpha_direct','kd_full_dynamic']:
        if arm=='kd_raw':outputs={0:d['prior']}
        else:
            outputs={}
            for value in seeds:
                seed(value);masked=x.copy();masked[:,512:]=0
                cols=list(range(7)) if arm=='kd_alpha_direct' else list(range(11)) if arm=='kd_full_dynamic' else []
                if cols:masked[:,np.array(cols)+512]=x[:,np.array(cols)+512]
                model=torch.nn.Sequential(torch.nn.Linear(523,64),torch.nn.ReLU(),torch.nn.Dropout(.15),torch.nn.Linear(64,5))
                opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01);xx=torch.from_numpy(masked);yy=torch.tensor(d['truth'],dtype=torch.long);prior=torch.from_numpy(d['prior']);idx=torch.from_numpy(np.flatnonzero(tr))
                for epoch in range(1 if args.smoke_test else 8):
                    model.train()
                    for b in idx[torch.randperm(len(idx))].split(512):
                        z=prior[b]+model(xx[b]);loss=torch.nn.functional.cross_entropy(z,yy[b]);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step()
                model.eval()
                with torch.no_grad():outputs[value]=d['prior']+model(xx).numpy()
                checkpoint(folder/'refinements'/arm/f'seed{value}.pt',dict(model=model.state_dict(),scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,seed=value,columns=cols))
        for value,z in outputs.items():
            def bundle(mask):return {k:(z[mask] if k=='logits' else d[k][mask]) for k in ['logits','truth','subjects','records','epoch_ids']}
            val=bundle(va);test=bundle(te);art,rows=calibrate(val,test,target);key=arm+'_'+str(value);artifacts[key]=art;scores[key]=rows;validation[key]=val
            dest=folder/'refinements'/arm/f'seed{value}';arrays(dest/'val_predictions.npz',val);arrays(dest/'test_predictions.npz',test)
    write(folder/'refinement_calibration.json',artifacts);write(folder/'refinement_results.json',scores)
    return scores

def contracts(device):
    x=torch.randn(1,2,3,3000,device=device);mask=torch.tensor([[True,False]],device=device)
    for role in ['teacher','student']:
        model=EarModel(role).to(device).eval()
        with torch.no_grad():
            a,_=model(x,mask);changed=x.clone()
            if role=='teacher':changed[:,:,0]=float('nan')
            else:changed[:,:,1:]=float('nan')
            changed[:,1]=float('nan');b,_=model(changed,mask);torch.testing.assert_close(a[mask],b[mask]);assert torch.isfinite(a[mask]).all()
        del model
    return dict(teacher_excludes_ear=True,students_exclude_scalp_eog=True,padding_nan_ignored=True)

def summarize(out,reports,smoke):
    allscores={}
    for f in plan():
        path=out/f'fold{f["fold"]:02d}'/'refinement_results.json'
        if path.exists():
            for arm,rows in json.loads(path.read_text()).items():allscores.setdefault(arm,[]).extend(rows)
    full=all((out/f'fold{i:02d}/complete.json').exists() for i in range(10))
    result={};table=[];paired_result={}
    for arm,rows in allscores.items():
        for calibration in ['raw','temperature']:
            for rule in ['argmax','fixed_0.5','validation_matched_recall']:
                selected=[r for r in rows if r['calibration']==calibration and r['rule']==rule]
                if not selected:continue
                result[arm+'/'+calibration+'/'+rule]=aggregate(selected)
                for r in selected:table.append(dict(arm=arm,**r))
                if arm!='kd_raw_0':
                    ref=[r for r in allscores['kd_raw_0'] if r['calibration']==calibration and r['rule']==rule]
                    paired_result[arm+'/'+calibration+'/'+rule]=paired(ref,selected)
    reports.mkdir(parents=True,exist_ok=True)
    if table:
        with (reports/'eesm23_loso_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write(reports/'eesm23_loso_metrics.json',dict(complete_10fold=full,smoke_only=smoke,summary=result,paired=paired_result,uncertainty='Conditional on fitted models, subject bootstrap 10000; no retraining uncertainty'))
    text='# گزارش LOSO دادهٔ EESM23\n\n'+('این فقط آزمون کوتاه اتصال مدل‌های واقعی است و دقت پژوهشی محسوب نمی‌شود.\n\n' if smoke else 'آموزش ۱۰ دور '+('تکمیل شده است.\n\n' if full else 'هنوز کامل نشده است.\n\n'))
    text+='|مدل و بذر|AP میانگین±SD|Macro-F1 میانگین±SD|N1-F1 میانگین±SD|تعداد افراد|\n|---|---|---|---|---|\n'
    for key,v in result.items():
        if not key.endswith('/temperature/argmax'):continue
        cells=[f'{100*v[k]["mean"]:.2f} ± {100*v[k]["std"]:.2f}' for k in ['N1_AP','Macro_F1','N1_F1']]
        text+='|'+key+'|'+'|'.join(cells)+'|'+str(v['N1_AP']['n_subjects'])+'|\n'
    text+='\nCSV شامل تمام افراد، دو وضعیت کالیبراسیون، آستانهٔ ثابت و آستانهٔ انتخاب‌شده فقط از validation است. JSON شامل فاصلهٔ اطمینان ۱۰۰۰۰ bootstrap افراد و اختلاف زوجی مدل‌هاست. اعداد بذرها جدا گزارش می‌شوند.\n'
    (reports/'eesm23_loso_report_fa.md').write_text(text,encoding='utf8')

def main():
    global ACTIVE_PRECISION,ACTIVE_NORM,NIGHT_METADATA
    ap=argparse.ArgumentParser();ap.add_argument('--folds',default='all');ap.add_argument('--epochs',type=int,default=40);ap.add_argument('--patience',type=int,default=8);ap.add_argument('--batch',type=int,default=4);ap.add_argument('--out-dir',type=Path,default=W/'runs/eesm23_loso');ap.add_argument('--precision',choices=['bf16','fp32','fp16'],default='bf16');ap.add_argument('--norm',choices=['global_train',ROBUST_MODE],default='global_train');ap.add_argument('--smoke-test',action='store_true');ap.add_argument('--plan-only',action='store_true');args=ap.parse_args()
    assert args.epochs>0 and args.batch>0 and args.patience>0
    device='cuda' if torch.cuda.is_available() else 'cpu'
    ACTIVE_PRECISION=args.precision if device=='cuda' else 'fp32'
    ACTIVE_NORM=args.norm
    if device=='cuda' and ACTIVE_PRECISION=='bf16':assert torch.cuda.is_bf16_supported(),'Use --precision fp32 on GPUs without BF16'
    smoke_name='_smoke_eesm23_robust' if ACTIVE_NORM==ROBUST_MODE else '_smoke_eesm23_loso'
    if args.smoke_test:args.epochs=1;args.patience=1;args.out_dir=W/'runs'/smoke_name
    out=args.out_dir.resolve();assert out.is_relative_to(W.resolve()) and out not in [W.resolve(),ROOT.resolve()]
    assert out!=W.resolve()/'runs/eesm23_loso_bf16','V1 is immutable; choose a separate output directory'
    if ACTIVE_NORM==ROBUST_MODE:assert out.name in ['eesm23_loso_robust',smoke_name]
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.55);torch.cuda.reset_peak_memory_stats()
    seed(20261228);records=inventory();folds=plan();wanted=[0] if args.smoke_test else list(range(10)) if args.folds=='all' else [int(v) for v in args.folds.split(',')]
    NIGHT_METADATA=night_metadata(records) if ACTIVE_NORM==ROBUST_MODE else {}
    assert wanted and len(wanted)==len(set(wanted)) and set(wanted)<=set(range(10))
    sources=[Path(__file__),W/'run_eesm23_loso.py',W/'night_normalization.py',W/'subject_evaluation.py',W/'n1_screen/features.py',OLD/'kd_pipeline.py',OLD/'provided_architecture.py',OLD/'groupnorm_adapter.py']
    proto=dict(folds=folds,records=records,source_hashes={str(f.relative_to(ROOT)):sha(f) for f in sources},epochs=args.epochs,patience=args.patience,batch=args.batch,device=device,precision=ACTIVE_PRECISION,smoke=args.smoke_test,refinement_seeds=SEEDS,refinement_arms=['kd_raw','kd_control','kd_alpha_direct','kd_full_dynamic'],norm='GroupNorm; train stats',loss='CE N1weight2 + KL T3 +0.5cosine',amp_initial_scale=128 if ACTIVE_PRECISION=='fp16' else None,calibration='two inner validation subjects only',context='offline BiGRU and offline prepared filtering')
    if ACTIVE_NORM==ROBUST_MODE:
        baseline=W/'runs/eesm23_loso_bf16/protocol.json';v1=json.loads(baseline.read_text())
        for key in ['folds','records','batch','device','precision','refinement_seeds','refinement_arms','loss','amp_initial_scale','calibration','context']:
            assert proto[key]==v1[key],f'V1 contract changed: {key}'
        if not args.smoke_test:
            assert proto['epochs']==v1['epochs'] and proto['patience']==v1['patience']
        proto.update(normalization_mode=ACTIVE_NORM,night_normalization=NIGHT_METADATA,
                     baseline_protocol_sha256=sha(baseline),
                     norm='GroupNorm; independent complete-night median/IQR scaling and clip10',
                     normalization_scope='label-free whole-night offline adaptation; not causal online',
                     dynamic_feature_signal='same robustly normalized and clipped ear waveform')
    protocol=out/'protocol.json'
    if protocol.exists():assert json.loads(protocol.read_text())==proto,'Protocol/input/source drift; use a separate run'
    else:write(protocol,proto)
    if args.plan_only:
        write(W/'protocols'/('eesm23_loso_robust_protocol.json' if ACTIVE_NORM==ROBUST_MODE else 'eesm23_loso_protocol.json'),proto)
        print('Validated all10 splits, 19 nights, 12226 epochs; no training started',flush=True)
        return
    # Prevent two launchers from writing the same fold/checkpoint concurrently.
    lock=(out/'.runner.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:lock.close();raise RuntimeError('Another LOSO runner owns this output directory')
    atexit.register(lock.close)
    assertions=contracts(device);timing=[];start=time.perf_counter()
    for i in wanted:
        args.fold=i;folder=out/f'fold{i:02d}'
        if (folder/'complete.json').exists():continue
        split={k:[r for r in records if r['subject'] in folds[i][k+'_subjects']] for k in ['train','val','test']}
        write(folder/'split.json',split);stats=statistics(split['train']);write(folder/'train_stats.json',stats)
        if ACTIVE_NORM==ROBUST_MODE:
            write(folder/'night_normalization.json',{k:{r['record']:NIGHT_METADATA[r['record']] for r in rows} for k,rows in split.items()})
        assert set(stats['fit_subjects']).isdisjoint(folds[i]['val_subjects']+folds[i]['test_subjects'])
        teacher=None
        for arm in ARMS:
            if arm=='student_kd':teacher=load_model(folder,'teacher',device)
            timing.append(train(arm,folder,split,stats,args,device,teacher))
        del teacher;gc.collect()
        frozen={arm:sha(folder/arm/'best.pt') for arm in ARMS};write(folder/'frozen_deep.json',frozen)
        # Refinements and calibration use fixed hyperparameters; no test selection.
        kd=load_model(folder,'student_kd',device);data=embeddings(kd,split,stats,device,args.smoke_test);del kd;gc.collect();refine(data,folder,args,device)
        for arm in ARMS:
            if not (folder/arm/'test_predictions.npz').exists():
                model=load_model(folder,arm,device);a=predict(model,split['test'],stats,device,args.smoke_test);arrays(folder/arm/'test_predictions.npz',a);del model;gc.collect()
        assert all(sha(folder/arm/'best.pt')==value for arm,value in frozen.items())
        write(folder/'complete.json',dict(fold=i,smoke=args.smoke_test,test_subject=folds[i]['test_subjects'],test_epochs=sum(r['epochs'] for r in split['test'])))
    reports=(W/'reports/eesm23_loso_robust_smoke' if args.smoke_test else W/'reports/eesm23_loso_robust_engine') if ACTIVE_NORM==ROBUST_MODE else (W/'reports/smoke_eesm23_loso' if args.smoke_test else W/'reports')
    summarize(out,reports,args.smoke_test)
    peak=int(torch.cuda.max_memory_allocated()) if device=='cuda' else 0
    record=dict(status='PASS',scope='real-model microfixture; two training batches per deep arm' if args.smoke_test else 'requested folds',folds=wanted,seconds=time.perf_counter()-start,device=device,peak_allocated_VRAM_bytes=peak,peak_reserved_VRAM_bytes=int(torch.cuda.max_memory_reserved()) if device=='cuda' else 0,arms=timing,contracts=assertions,split_counts={'train':7,'val':2,'test':1},all19nights=12226)
    write(reports/'run_verification.json',record);print(json.dumps(record,indent=2),flush=True)
    if args.smoke_test:
        # Only the explicitly named disposable smoke directory is eligible for cleanup.
        assert out==W.resolve()/'runs'/smoke_name
        lock.close()
        shutil.rmtree(out)
