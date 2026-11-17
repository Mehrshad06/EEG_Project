from pathlib import Path
import json,time,os,gc,sys,hashlib
import torch,numpy as np
import sleep_pipeline as p
from benchmark_models_screen_v1 import Architecture,CARDS
BASE=p.WORK/'runs/comprehensive_screen_20261115';BASE.mkdir(parents=True,exist_ok=True)
MAX_EPOCHS=12;PATIENCE=4;SEED=42
# This is DEVELOPMENT screening, not a fresh test. The previous held-out test is never opened.
def atomic(obj,path):
 torch.save(obj,path.with_suffix('.tmp'));os.replace(path.with_suffix('.tmp'),path)
def train(kind,alpha):
 name=kind+('_alpha' if alpha else '_noalpha');run=BASE/name;run.mkdir(exist_ok=True)
 if (run/'complete.json').exists():return json.loads((run/'complete.json').read_text())
 batch=64 if kind=='iit_adapted' else 16
 torch.manual_seed(SEED);np.random.seed(SEED);model=Architecture(kind,alpha).cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-3);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,min_lr=1e-6);scaler=torch.amp.GradScaler('cuda');criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(stats['weights'],device='cuda',dtype=torch.float32),ignore_index=-100)
 start_ep=0;best=-1;stale=0;history=[]
 if (run/'last.pt').exists():
  c=torch.load(run/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(c['model']);opt.load_state_dict(c['opt']);sched.load_state_dict(c['sched']);scaler.load_state_dict(c['scaler']);start_ep=c['epoch'];best=c['best'];stale=c['stale'];history=c['history'];batch=c['batch'];torch.set_rng_state(c['rng']);torch.cuda.set_rng_state_all(c['cuda_rng']);np.random.set_state(c['np_rng'])
 p.save_json(run/'card.json',dict(name=name,architecture=CARDS[kind],alpha=alpha,seed=SEED,max_epochs=MAX_EPOCHS,patience=PATIENCE,batch=batch,split=split,stats=stats,parameters=sum(q.numel() for q in model.parameters()),test_access=False))
 for ep in range(start_ep,MAX_EPOCHS):
  model.train();start=time.time();losses=[];opt.zero_grad(set_to_none=True)
  subset_rng=np.random.default_rng(SEED+ep)
  subset=torch.utils.data.Subset(train_ds,subset_rng.choice(len(train_ds),min(3072,len(train_ds)),replace=False).tolist())
  for step,(x,a,y) in enumerate(p.loader(subset,batch,True)):
   x,a,y=x.cuda(),a.cuda(),y.cuda();opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda'):
    z=model(x,a);loss=criterion(z.reshape(-1,5),y.reshape(-1))
   if not torch.isfinite(loss):raise FloatingPointError(f'Loss failed {name} {ep} {step}')
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();losses.append(loss.item())
   if step%200==0:p.save_json(BASE/'progress.json',dict(model=name,epoch=ep+1,step=step,loss=float(np.mean(losses)),time=time.time()))
  val,truth,pred=p.evaluate(model,p.loader(val_ds,batch),torch.device('cuda'));sched.step(val['macro_f1'])
  history.append(dict(epoch=ep+1,loss=float(np.mean(losses)),validation=val,seconds=time.time()-start))
  if val['macro_f1']>best:
   best=val['macro_f1'];stale=0;atomic(dict(model=model.state_dict(),kind=kind,alpha=alpha,stats=stats,epoch=ep+1),run/'best.pt');np.savez_compressed(run/'validation_predictions.npz',truth=truth,pred=pred)
  else:stale+=1
  atomic(dict(model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),scaler=scaler.state_dict(),epoch=ep+1,best=best,stale=stale,history=history,batch=batch,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),np_rng=np.random.get_state()),run/'last.pt');p.save_json(run/'history.json',history)
  print(name,'epoch',ep+1,'macroF1',round(val['macro_f1'],4),'seconds',round(time.time()-start,1),flush=True)
  if stale>=PATIENCE:break
 bestrow=max(history,key=lambda h:h['validation']['macro_f1']);result=dict(name=name,kind=kind,alpha=alpha,seed=SEED,epochs=len(history),best_epoch=bestrow['epoch'],validation=bestrow['validation'],parameters=sum(q.numel() for q in model.parameters()),training_seconds=sum(h['seconds'] for h in history));p.save_json(run/'complete.json',result)
 del model,opt,scaler;gc.collect();torch.cuda.empty_cache();return result
if __name__=='__main__':
 assert torch.cuda.is_available();p.seed_all();split=p.make_split();trainfolders=[p.prepare(r) for r in split['train']];valfolders=[p.prepare(r) for r in split['val']];stats=p.training_stats(trainfolders);train_ds=p.SleepSequences(trainfolders,stats);val_ds=p.SleepSequences(valfolders,stats)
 p.save_json(BASE/'protocol.json',dict(split=split,stats=stats,model_cards=CARDS,max_epochs=MAX_EPOCHS,patience=PATIENCE,seed=SEED,scope='screening: 3072 randomly selected sequences per epoch, full validation. Not independent test or paper reproduction',test_excluded=True))
 results=[]
 for kind in ['tiny_code','deep_adapted','seq2seq_adapted','spectral_gru','ours','iit_adapted']:
  for alpha in [False,True]:
   results.append(train(kind,alpha));p.save_json(BASE/'comparison.json',results)
 print('ALL DEVELOPMENT RUNS COMPLETE. Previous test NOT read.',flush=True)
