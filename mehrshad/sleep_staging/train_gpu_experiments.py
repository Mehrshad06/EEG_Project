from pathlib import Path
import sys, time, json, os, gc
import torch, numpy as np
import sleep_pipeline as p
BASE=p.WORK/'runs/gpu4070_20261115'
BASE.mkdir(parents=True,exist_ok=True)
def atomic_torch(obj,path):
 tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def train_candidate(name,alpha,weight_mode='sqrt'):
 p.CFG.update(alpha=alpha,epochs=40,batch_size=16,patience=8,norm='group' if name=='alpha_groupnorm' else 'batch')
 run=BASE/name;run.mkdir(exist_ok=True)
 if (run/'complete.json').exists():return json.loads((run/'complete.json').read_text())
 p.seed_all();model=p.SleepNet().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-3)
 scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=3,min_lr=1e-6)
 scaler=torch.amp.GradScaler('cuda');weights=stats['weights'] if weight_mode=='sqrt' else [1,1.5,1,1,1]
 criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,device='cuda',dtype=torch.float32),ignore_index=-100)
 best=-1.;stale=0;history=[];first=0;batch=16
 if (run/'last.pt').exists():
  c=torch.load(run/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);scheduler.load_state_dict(c['scheduler']);scaler.load_state_dict(c['scaler']);first=c['epoch'];best=c['best'];stale=c['stale'];history=c['history'];batch=c['batch']
  torch.set_rng_state(c['torch_rng']);np.random.set_state(c['numpy_rng']);torch.cuda.set_rng_state_all(c['cuda_rng'])
 p.save_json(run/'config.json',dict(config=p.CFG,weight_mode=weight_mode,stats=stats,split=split,device=torch.cuda.get_device_name()))
 for epoch in range(first,40):
  model.train();losses=[];start=time.time()
  for step,(x,a,y) in enumerate(p.loader(train_ds,batch,True)):
   x,a,y=x.cuda(non_blocking=True),a.cuda(non_blocking=True),y.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda'):
    logits=model(x,a);loss=criterion(logits.reshape(-1,5),y.reshape(-1))
   if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss {name} {epoch} {step}')
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();losses.append(loss.item())
   if step%200==0:
    p.save_json(BASE/'progress.json',dict(candidate=name,epoch=epoch+1,step=step,loss=float(np.mean(losses)),gpu_allocated_MB=torch.cuda.memory_allocated()/2**20,time=time.time()))
  val,_,_=p.evaluate(model,p.loader(val_ds,batch),torch.device('cuda'));scheduler.step(val['macro_f1'])
  history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation=val,seconds=time.time()-start,lr=opt.param_groups[0]['lr']))
  if val['macro_f1']>best:
   best=val['macro_f1'];stale=0;atomic_torch(dict(model=model.state_dict(),config=dict(p.CFG),stats=stats,epoch=epoch+1),run/'best.pt')
  else:stale+=1
  atomic_torch(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,best=best,stale=stale,history=history,batch=batch,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all()),run/'last.pt')
  p.save_json(run/'history.json',history)
  print(name,'epoch',epoch+1,'val_f1',round(val['macro_f1'],4),'accuracy',round(val['accuracy'],4),'seconds',round(time.time()-start,1),flush=True)
  if stale>=8:break
 result=dict(name=name,best_validation_macro_f1=best,epochs=len(history));p.save_json(run/'complete.json',result)
 del model,opt,scaler;gc.collect();torch.cuda.empty_cache();return result
if __name__=='__main__':
 assert torch.cuda.is_available(),'CUDA GPU required';print('GPU',torch.cuda.get_device_name(),flush=True)
 p.seed_all();split=p.make_split();train_folders=[];val_folders=[]
 for role,records,dest in [('train',split['train'],train_folders),('val',split['val'],val_folders)]:
  for i,r in enumerate(records):
   dest.append(p.prepare(r))
   if i%10==0:print('Prepared',role,i+1,'/',len(records),flush=True)
 stats=p.training_stats(train_folders);train_ds=p.SleepSequences(train_folders,stats);val_ds=p.SleepSequences(val_folders,stats)
 print('Sequences',len(train_ds),len(val_ds),flush=True)
 p.save_json(BASE/'stats.json',stats)
 results=[]
 for name,alpha,mode in [('alpha_sqrt',True,'sqrt'),('baseline_sqrt',False,'sqrt'),('alpha_n1weight',True,'n1'),('alpha_groupnorm',True,'sqrt')]:
  results.append(train_candidate(name,alpha,mode));p.save_json(BASE/'validation_comparison.json',results)
 print('VALIDATION EXPERIMENTS COMPLETE; TEST STILL UNREAD',flush=True)
