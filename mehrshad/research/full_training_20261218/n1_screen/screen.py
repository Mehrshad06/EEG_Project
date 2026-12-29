"""Small deterministic head ablation. Run inputs.py first, then python screen.py."""
from inputs import W, OLD, CACHE, HERE, OUT, np, torch, read, json, sys, os, sha
from features import GROUPS, prepare, compute
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from scipy.special import softmax
import csv
from torch import nn
import torch.nn.functional as F

PAIRS={2:'N2',4:'REM',0:'W'}
SEED=433
THRESHOLD=.5
ARMS=['B','D','S','T','D+S','D+T','S+T','D+S+T']
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

def csv_write(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp,path)

def data(name):
    meta=read(OUT/(name+'_inputs.json'))
    parts=[]
    for row in meta['records']:
        r=row['record']
        with np.load(CACHE/(name+'_'+r+'_emb.npz')) as emb:
            h=emb['h']
            assert str(emb['checkpoint'])==meta['checkpoint_sha256']
        with np.load(CACHE/(r+'.npz')) as a:
            ids=a['ids']
            y=a['y']
            dyn=prepare(r)
            # A per-night real-data prefix check, including IAF state and any gaps.
            np.testing.assert_allclose(compute(a['x'][:12],ids[:12]),dyn[:12],atol=1e-5)
        valid=np.r_[False,np.diff(ids)==1]
        trans=valid&(y!=np.roll(y,1))
        edge=trans|np.r_[trans[1:],False]
        delta=np.diff(h,axis=0,prepend=h[:1])
        delta[~valid]=0
        parts.append((h,delta,dyn,y,valid,trans,edge,ids,
                      np.repeat(row['subject'],len(y)),np.repeat(r,len(y)),np.repeat(row['group'],len(y))))
    return list(map(np.concatenate,zip(*parts)))

def fit_head(x,y,valid,tr,train,aux,prior=None):
    # Identical initialization, input width and mini-batch order in every arm.
    torch.manual_seed(SEED)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,7))
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    xx=torch.from_numpy(x)
    yy=torch.as_tensor(y,dtype=torch.long)
    ok=torch.as_tensor(valid)
    tt=torch.as_tensor(tr,dtype=torch.float32)
    idx=torch.from_numpy(np.flatnonzero(train))
    prior=None if prior is None else torch.from_numpy(prior)
    for epoch in range(8):
        model.train()
        for b in idx[torch.randperm(len(idx))].split(512):
            z=model(xx[b])
            stage=z[:,:5] if prior is None else prior[b]+z[:,:5]
            loss=F.cross_entropy(stage,yy[b])
            if aux:
                v=ok[b]
                if v.any():
                    loss=loss+.2*F.binary_cross_entropy_with_logits(z[v,5],tt[b][v])
                loss=loss+.15*F.binary_cross_entropy_with_logits(z[:,6],(yy[b]==1).float())
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
    model.eval()
    with torch.no_grad():
        val=~torch.from_numpy(train)
        out=model(xx[val])
        if prior is not None:
            out[:,:5]+=prior[val]
        return out.numpy()

def decision(prob,mode):
    if mode=='argmax':
        return prob.argmax(1)
    p=prob.copy()
    p[:,1]=-1
    return np.where(prob[:,1]>=THRESHOLD,1,p.argmax(1))

def metrics(y,prob,mode):
    assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-5)
    pred=decision(prob,mode)
    c=confusion_matrix(y,pred,labels=range(5))
    tp=int(c[1,1])
    fp=int(c[:,1].sum()-tp)
    n1=int(c[1].sum())
    f1=f1_score(y,pred,labels=range(5),average=None,zero_division=0)
    assert c.sum()==len(y) and np.isclose(f1[1],2*tp/max(1,tp+fp+n1))
    r=dict(n=len(y),true_N1=n1,AP=average_precision_score(y==1,prob[:,1]) if n1 else None,
           macro_F1=f1.mean(),N1_F1=f1[1],precision=tp/(tp+fp) if tp+fp else None,
           recall=tp/n1 if n1 else None,TP=tp,FP=fp,FN=n1-tp)
    for j,k in PAIRS.items():
        n=int(c[j].sum())
        r['N1_to_'+k]=c[1,j]/n1 if n1 else None
        r[k+'_to_N1']=c[j,1]/n if n else None
        r['pair_'+k]=(c[1,j]+c[j,1])/(n+n1) if n+n1 else None
    return r

@torch.inference_mode()
def contextual(name,h,valid):
    from groupnorm_adapter import GroupNormModel
    base=OLD/'runs/edf20_gn_pilot' if name=='pilot' else W/'runs/nested20'/name
    f=base/'student_ce/best.pt'
    assert sha(f)==read(OUT/(name+'_inputs.json'))['checkpoint_sha256']
    m=GroupNormModel('student').eval()
    m.load_state_dict(torch.load(f,map_location='cpu',weights_only=False)['model'])
    cuts=np.r_[np.flatnonzero(~valid),len(h)]
    blocks=[]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        z=torch.from_numpy(h[lo:hi]).unsqueeze(0)
        blocks.append((m.net.gru(z)[0]+z)[0])
    full=torch.cat(blocks)
    return full.numpy(),m.net.classifier(full).numpy()

def fit(name,offline_run=False):
    h,delta,dyn,y,valid,tr,edge,ids,sid,rec,group=data(name)
    train=group=='train'
    val=group=='val'
    assert np.array_equal(~train,val) and set(sid[train]).isdisjoint(sid[val])
    assert len(set(zip(rec,ids)))==len(y)
    prior=None
    prefix=('offline_' if offline_run else '')+name
    if offline_run:
        assert name!='ear'
        h,prior=contextual(name,h,valid)
        delta=np.diff(h,axis=0,prepend=h[:1])
        delta[~valid]=0
    x=np.c_[h,delta,dyn].astype('float32')
    x=StandardScaler().fit(x[train]).transform(x).clip(-8,8)
    pairs=[]
    for k in PAIRS:
        use=train&np.isin(y,[1,k])
        m=LogisticRegression(C=.01,max_iter=600).fit(x[use,:256],y[use]==1)
        assert m.n_iter_.max()<600
        pairs.append(m.decision_function(x[val,:256]))
    odds=np.stack(pairs,axis=1)
    scores={}
    aux_results=[]
    probs={}
    def record(arm,p,offline=False):
        probs[arm]=p
        for mode in ['argmax','N1>=0.50']:
            scores[arm,mode]=dict(dataset=name,arm=arm,rule=mode,offline=offline or offline_run,**metrics(y[val],p,mode))
    if name!='ear':
        for arm in ['student_ce','student_kd']:
            base=OLD/'runs/edf20_gn_pilot' if name=='pilot' else W/'runs/nested20'/name
            with np.load(base/arm/'validation_predictions.npz') as a:
                for orig,key in [(ids,'epoch_ids'),(sid,'subjects'),(rec,'records'),(y,'truth')]:
                    np.testing.assert_array_equal(orig[val],a[key])
                record('original_'+arm,a['prob'],True)
                if offline_run and arm=='student_ce':
                    agreement=float(np.mean(prior[val].argmax(1)==a['prob'].argmax(1)))
                    assert agreement>.99
                    print('CPU/archived AMP prediction agreement',name,agreement,flush=True)
                    record('frozen_CE_CPU',softmax(prior[val],axis=1),True)
    for group_name,columns in [('B',[]),('D',list(range(11))),*({} if offline_run else GROUPS).items()]:
        a=x.copy()
        a[:,512:]=0
        a[:,np.array(columns,dtype=int)+512]=x[:,np.array(columns,dtype=int)+512]
        for aux in ([False,True] if group_name in ['B','D'] else [False]):
            z=fit_head(a,y,valid,tr,train,aux,prior)
            arm=('T' if group_name=='B' else 'D+T') if aux else group_name
            record(arm,softmax(z[:,:5],axis=1))
            if aux:
                keep=valid[val]
                aux_results.append(dict(arm=arm,transition_AP=average_precision_score(tr[val][keep],z[keep,5]),
                                         N1_aux_AP=average_precision_score(y[val]==1,z[:,6])))
            if group_name in ['B','D']:
                # Specialists replace half of the average log-odds residual.
                # No threshold fitting, no target-label routing at inference.
                fused=z[:,:5].copy()
                base_odds=fused[:,1,None]-fused[:,list(PAIRS)]
                fused[:,1]+=.5*(odds-base_odds).mean(axis=1)
                label=('D+' if group_name=='D' else '')+'S'+('+T' if aux else '')
                record(label,softmax(fused,axis=1))
        print(name,group_name,flush=True)
    # Matched-recall diagnostic: compare precision among the top 25% of true N1
    # retrieved in rank order. Pure evaluation, never a deployed threshold.
    target=int(np.ceil((y[val]==1).sum()*.25))
    for (arm,mode),r in scores.items():
        order=np.argsort(-probs[arm][:,1],kind='stable')
        count=np.flatnonzero(np.cumsum(y[val][order]==1)>=target)[0]+1
        r['precision_at_25recall']=target/count
    np.savez_compressed(CACHE/(prefix+'_validation.npz'),truth=y[val],subjects=sid[val],
                        ids=ids[val],records=rec[val],boundary=edge[val],**probs)
    csv_write(OUT/(prefix+'_metrics.csv'),list(scores.values()))
    csv_write(OUT/(prefix+'_aux.csv'),aux_results)
    fine=[]
    for arm,p in probs.items():
        for key,sel in [(s,sid[val]==s) for s in np.unique(sid[val])]+[('boundary',edge[val]),('interior',~edge[val])]:
            for mode in ['argmax','N1>=0.50']:
                fine.append(dict(dataset=name,arm=arm,subset=key,rule=mode,**metrics(y[val][sel],p[sel],mode)))
    csv_write(OUT/(prefix+'_subgroups.csv'),fine)
    print('FINISHED',name,flush=True)

if __name__=='__main__':
    if '--offline' in sys.argv:
        for k in ['fold01','fold02','fold03','pilot']:
            fit(k,True)
    else:
        for k in sys.argv[1:] or ['fold01','ear','fold02','fold03','pilot']:
            fit(k)
