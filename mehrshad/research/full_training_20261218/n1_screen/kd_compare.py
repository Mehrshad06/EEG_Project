"""Controlled CPU ablation on immutable KD checkpoints. No validation tuning."""
import screen as s
from screen import W, OUT, np, torch, read, csv_write, softmax, StandardScaler, metrics, sha
from kd_inputs import KD, REPORT, FOLDS, load_student, save
import json,sys

SEEDS=(433,434,435)
ARMS=('B','D','T','D+T')
RULES=('argmax','N1>=0.50')

@torch.inference_mode()
def offline(net,h,valid):
    cuts=np.r_[np.flatnonzero(~valid),len(h)]
    blocks=[]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        z=torch.from_numpy(h[lo:hi]).unsqueeze(0)
        blocks.append((net.gru(z)[0]+z)[0])
    context=torch.cat(blocks)
    return context.numpy(),net.classifier(context).numpy()

def inputs(name):
    meta=read(REPORT/(name+'_sources.json'))
    f=OUT/(name+'_inputs.json')
    assert sha(f)==meta['manifest']
    net,_,digest=load_student(name)
    assert digest==meta['checkpoint']
    _,_,dyn,y,valid,tr,edge,ids,sid,rec,group=s.data(name)
    parts=[]
    for row in read(f)['records']:
        r=row['record']
        with np.load(KD/(name+'_'+r+'.npz')) as a:
            assert str(a['source'])==meta['source'][r]==sha(s.CACHE/(r+'.npz'))
            assert str(a['checkpoint'])==digest and len(a['h'])==row['epochs']
            parts.append(a['h'])
    h=np.concatenate(parts)
    train=group=='train'
    val=group=='val'
    assert np.array_equal(val,~train) and not set(sid[train])&set(sid[val])
    assert len(set(zip(rec,ids)))==len(y)==len(h)
    assert np.array_equal(valid,np.r_[False,(np.diff(ids)==1)&(rec[1:]==rec[:-1])])
    return net,h,dyn,y,valid,tr,edge,ids,sid,rec,train,val

def run(name):
    net,emb,dyn,y,valid,tr,edge,ids,sid,rec,train,val=inputs(name)
    rows=[]
    groups=[]
    for mode in (['epoch'] if name=='ear' else ['offline','epoch']):
        store={}
        def record(arm,seed,p):
            store[arm+'_'+str(seed)]=p
            for rule in RULES:
                common=dict(dataset=name,mode=mode,arm=arm,seed=seed,rule=rule)
                rows.append(dict(**common,**metrics(y[val],p,rule)))
                for subset,mask in [('boundary',edge[val]),('interior',~edge[val])]+[
                        (sub,sid[val]==sub) for sub in np.unique(sid[val])]:
                    groups.append(dict(**common,subset=subset,**metrics(y[val][mask],p[mask],rule)))
        if mode=='offline':
            h,prior=offline(net,emb,valid)
            source=W/'runs/nested20'/name/'student_kd'
            with np.load(source/'validation_predictions.npz') as old:
                for key,col in [('truth',y),('subjects',sid),('records',rec),('epoch_ids',ids)]:
                    np.testing.assert_array_equal(old[key],col[val])
                cpu=softmax(prior[val],axis=1)
                agreement=float((cpu.argmax(1)==old['prob'].argmax(1)).mean())
                assert agreement>.99
                print(name,'argmax agreement',agreement,flush=True)
                assert np.isclose(metrics(y[val],old['prob'],'argmax')['macro_F1'],
                                  read(source/'complete.json')['best']['validation']['macro_f1'])
                record('KD_archive',0,old['prob'])
                record('KD_CPU',0,cpu)
        else:
            h,prior=emb,None
        delta=np.diff(h,axis=0,prepend=h[:1])
        delta[~valid]=0
        x=np.c_[h,delta,dyn].astype('float32')
        x=StandardScaler().fit(x[train]).transform(x).clip(-8,8)
        assert np.isfinite(x).all() and x.shape[1]==523
        for seed in SEEDS:
            s.SEED=seed
            for arm in ARMS:
                inp=x.copy()
                if 'D' not in arm:
                    inp[:,512:]=0
                logits=s.fit_head(inp,y,valid,tr,train,'T' in arm,prior)
                record(arm,seed,softmax(logits[:,:5],axis=1))
            print(name,mode,seed,flush=True)
        save(KD/(name+'_'+mode+'_scores.npz'),truth=y[val],subject=sid[val],
             record=rec[val],ids=ids[val],boundary=edge[val],**store)
        csv_write(REPORT/(name+'_metrics.csv'),rows)
        csv_write(REPORT/(name+'_subsets.csv'),groups)

if __name__=='__main__':
    for name in sys.argv[1:] or FOLDS+['ear']:
        run(name)
