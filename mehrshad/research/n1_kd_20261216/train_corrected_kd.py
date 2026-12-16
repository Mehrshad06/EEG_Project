"""Fixed 80/20 subject holdout pilot; separate validation for early stopping.
Five matched arms: teacher; student {CE,KD} x {standard,N1 focal+contrastive}.
Test is evaluated once only after all checkpoints and choices are hashed/frozen.
"""
from pathlib import Path
import argparse,json,time,gc,random,os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import kd_pipeline as p
VARIANTS=['teacher','student_ce','student_kd','student_focal_cl','student_kd_focal_cl']

def atomic(path,obj):
    temp=path.with_suffix('.tmp');torch.save(obj,temp);os.replace(temp,path)
def train(name,split,stats,args,teacher):
    run=p.WORK/'runs'/args.run/name;run.mkdir(parents=True,exist_ok=True)
    if (run/'complete.json').exists():return json.loads((run/'complete.json').read_text())
    role='teacher' if name=='teacher' else 'student';use_kd='kd' in name;extra='focal_cl' in name
    p.seed(args.seed if role=='teacher' else args.seed+1000);model=p.Model(role).cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-2);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=1e-6);scaler=torch.amp.GradScaler('cuda')
    ds=p.Sequences(split['train'],stats);weights=torch.tensor(stats['class_weights'],device='cuda');start=0;best=-1;stale=0;history=[]
    if (run/'last.pt').exists():
        ck=torch.load(run/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler']);start=ck['epoch'];best=ck['best'];stale=ck['stale'];history=ck['history'];torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
    p.save(run/'card.json',dict(role=role,kd=use_kd,n1_focal_contrast=extra,seed=args.seed if role=='teacher' else args.seed+1000,batch=args.batch,max_epochs=args.epochs,patience=args.patience,parameters=sum(q.numel() for q in model.parameters()),test_access=False))
    for epoch in range(start,args.epochs):
        if stale>=args.patience:break
        model.train();t0=time.perf_counter();losses=[]
        for x,y in DataLoader(ds,batch_size=args.batch,shuffle=True,num_workers=0,pin_memory=True):
            x,y=x.cuda(),y.cuda();mask=y>=0
            scale=torch.empty((len(x),1,2,1),device='cuda').uniform_(.85,1.15);x=x*scale+.05*torch.randn_like(x)
            tz=tf=None
            if use_kd:
                with torch.no_grad(),torch.autocast('cuda'):tz,tf=teacher(x,mask)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                logits,features=model(x,mask);loss,parts=p.loss_fn(logits,y,weights,tz,features,tf,n1_focal=extra,contrast=extra)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss {name} epoch{epoch+1}')
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
        sched.step();val=p.predict(model,split['val'],stats);m=p.metrics(val['truth'],val['prob'].argmax(1));row=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=m,seconds=time.perf_counter()-t0);history.append(row)
        if m['macro_f1']>best:
            best=m['macro_f1'];stale=0;atomic(run/'best.pt',dict(model=model.state_dict(),epoch=epoch+1,role=role,stats=stats));np.savez_compressed(run/'validation_predictions.npz',**val)
        else:stale+=1
        atomic(run/'last.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,best=best,stale=stale,history=history,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate()));p.save(run/'history.json',history)
        print(name,'epoch',epoch+1,'Val MF1',round(m['macro_f1'],4),'N1',round(m['per_stage_f1'][1],4),'seconds',round(row['seconds'],1),flush=True)
        if stale>=args.patience:break
    result=dict(name=name,epochs=len(history),best=max(history,key=lambda r:r['validation']['macro_f1']),test_access=False);p.save(run/'complete.json',result);del model,opt,scaler;gc.collect();torch.cuda.empty_cache();return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='edf20_corrected_pilot');parser.add_argument('--epochs',type=int,default=12);parser.add_argument('--patience',type=int,default=4);parser.add_argument('--batch',type=int,default=4);parser.add_argument('--seed',type=int,default=42);parser.add_argument('--evaluate',action='store_true');args=parser.parse_args()
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.70);p.seed(args.seed);base=p.WORK/'runs'/args.run;base.mkdir(parents=True,exist_ok=True);split=p.make_split()
    protocol=dict(args=vars(args)|{'evaluate':False},split=split,code={name:p.digest(p.WORK/name) for name in ['kd_pipeline.py','provided_architecture.py','train_corrected_kd.py']},scope='Corrected fixed-split pilot,12train/4val/4test subjects;20% test. Historically exposed SleepEDF cohort,not fresh independent external validation. Not SSC-SleepNet reproduction.',selection='validation macroF1 only',comparison='Same student architecture,initial seed,optimizer,augmentation and budgets;2x2 KD and N1 loss ablation')
    f=base/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==protocol,'Protocol/source changed; use a new run folder'
    else:p.save(f,protocol)
    stats=p.training_stats(split['train']);p.save(base/'train_stats.json',stats)
    if args.evaluate:
        rows=[json.loads((base/name/'complete.json').read_text()) for name in VARIANTS];freeze=dict(protocol_sha256=p.digest(f),checkpoints={name:p.digest(base/name/'best.pt') for name in VARIANTS},selected_student=max([r for r in rows if r['name']!='teacher'],key=lambda r:r['best']['validation']['macro_f1'])['name'],test_is_fresh=False)
        marker=base/'test_complete.json'
        if marker.exists():print('Already evaluated; inspect saved test results');return
        ff=base/'frozen_test_protocol.json'
        if ff.exists():assert json.loads(ff.read_text())==freeze
        else:p.save(ff,freeze)
        results={};reference=None
        for name in VARIANTS:
            ck=torch.load(base/name/'best.pt',map_location='cpu',weights_only=False);model=p.Model(ck['role']).cuda();model.load_state_dict(ck['model']);a=p.predict(model,split['test'],stats)
            if reference is None:reference=a['truth']
            else:np.testing.assert_array_equal(reference,a['truth'])
            np.savez_compressed(base/name/'test_predictions.npz',**a);m=p.metrics(a['truth'],a['prob'].argmax(1));results[name]=dict(pooled=m,per_subject={sid:p.metrics(a['truth'][a['subjects']==sid],a['prob'][a['subjects']==sid].argmax(1)) for sid in sorted(set(a['subjects']))});p.save(base/'test_comparison.json',results);print('FROZEN TEST',name,m['macro_f1'],m['per_stage_f1'][1],flush=True);del model;gc.collect();torch.cuda.empty_cache()
        p.save(marker,dict(models=len(results),subjects=4,epochs=len(reference),test_is_fresh=False));return
    rows=[];teacher=None
    for name in VARIANTS:
        if name!='teacher' and teacher is None:
            teacher=p.Model('teacher').cuda();teacher.load_state_dict(torch.load(base/'teacher/best.pt',map_location='cpu',weights_only=False)['model']);teacher.eval();teacher.requires_grad_(False)
        rows.append(train(name,split,stats,args,teacher));p.save(base/'validation_comparison.json',rows)
    p.save(base/'train_complete.json',dict(models=len(rows),test_access=False));print('ALL FIVE DEVELOPMENT ARMS COMPLETE; test not opened',flush=True)
if __name__=='__main__':main()
