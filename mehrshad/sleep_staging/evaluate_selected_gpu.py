import sleep_pipeline as p
import torch,numpy as np,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=p.WORK/'runs/gpu4070_20261115'
if __name__=='__main__':
 results=json.loads((BASE/'validation_comparison.json').read_text());assert len(results)==4
 winner=max(results,key=lambda r:r['best_validation_macro_f1']);run=BASE/winner['name'];final=BASE/'final_test';final.mkdir(exist_ok=True)
 if (final/'test_evaluated.json').exists():raise RuntimeError('Final test already evaluated. Read saved outputs.')
 c=torch.load(run/'best.pt',map_location='cpu',weights_only=False);p.CFG.update(c['config'])
 config=json.loads((run/'config.json').read_text());split=config['split'];assert split==json.loads((p.WORK/'subject_split.json').read_text())
 p.save_json(final/'selection_frozen.json',dict(selected=winner,comparison=results,checkpoint_sha256=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),reason='Maximum validation macro F1; test not used for selection'))
 model=p.SleepNet().cuda();model.load_state_dict(c['model']);stats=c['stats'];by={};ys=[];ps=[];ids=[]
 for subject in sorted({r['subject'] for r in split['test']}):
  folders=[p.prepare(r) for r in split['test'] if r['subject']==subject];ds=p.SleepSequences(folders,stats)
  score,y,pred=p.evaluate(model,p.loader(ds,1),torch.device('cuda'));by[subject]=score
  ys.extend(y.tolist());ps.extend(pred.tolist());ids.extend([subject]*len(y));print(subject,score['macro_f1'],flush=True)
 result=dict(selected=winner,checkpoint_epoch=c['epoch'],pooled=p.metrics(ys,ps),per_subject=by)
 vals=np.asarray([s['macro_f1'] for s in by.values()]);rng=np.random.default_rng(42);boots=rng.choice(vals,(10000,len(vals)),replace=True).mean(axis=1)
 result['subject_mean_macro_f1']=float(vals.mean());result['subject_mean_macro_f1_bootstrap95']=np.quantile(boots,[.025,.975]).tolist()
 p.save_json(final/'test_results.json',result);np.savez_compressed(final/'predictions.npz',y=ys,prediction=ps,subject=ids)
 p.save_json(final/'test_evaluated.json',dict(checkpoint_sha256=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),model_changes_after_test_forbidden=True))
 cm=np.asarray(result['pooled']['confusion']);fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
 for i in range(5):
  for j in range(5):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]/cm[i].sum()>.5 else 'black')
 ax.set_xticks(range(5),p.NAMES);ax.set_yticks(range(5),p.NAMES);ax.set(xlabel='Predicted',ylabel='Reference',title='Held-out 20 subjects — row-normalized confusion');fig.colorbar(im);fig.tight_layout();fig.savefig(final/'confusion.png',dpi=160)
 fig,axes=plt.subplots(1,2,figsize=(12,4))
 for r in results:
  h=json.loads((BASE/r['name']/'history.json').read_text());axes[0].plot([x['epoch'] for x in h],[x['validation']['macro_f1'] for x in h],label=r['name'])
 axes[0].set(xlabel='Epoch',ylabel='Validation macro F1',title='Model selection without test');axes[0].legend(fontsize=8)
 axes[1].bar(p.NAMES,result['pooled']['per_stage_f1']);axes[1].set(ylim=(0,1),ylabel='F1',title='Final held-out test');fig.tight_layout();fig.savefig(final/'learning_and_stages.png',dpi=160)
 print(json.dumps(result['pooled']),flush=True)
