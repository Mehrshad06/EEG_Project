"""Reconstruct prior logistic validation baselines using the original feature definitions."""
from screen import W,OUT,sys,np,csv_write,metrics
sys.path.insert(0,str(W))
import validation_study as legacy

def run(ear):
    name='ear' if ear else 'pilot'
    parts=[]
    for group,subject,rec,d in legacy.records(ear):
        y=np.load(d/'y.npy')
        ids=np.load(d/'ids.npy')
        x=np.load(d/'x.npy',mmap_mode='r')
        b,a=legacy.features(x,ids)
        parts.append((b[:,0],a[:,0],y,np.repeat(group,len(y))))
    b,a,y,group=map(np.concatenate,zip(*parts))
    train=group=='train'
    val=group=='val'
    assert val.sum()==(2840 if ear else 8083)
    import csv
    path=W/'reports'/(('EESM23' if ear else 'EDF20_pilot')+'_alpha_KD_validation.csv')
    with path.open(encoding='utf-8-sig') as f:
        old={r['model']:r for r in csv.DictReader(f)}
    rows=[]
    for label in ('base','base+alpha','base+alpha+N1weight'):
        x=b if label=='base' else np.c_[b,a]
        weight=np.sqrt(np.sum(y[train]==2)/np.sum(y[train]==1)) if 'N1weight' in label else 1.
        p=legacy.fit(x[train],y[train],n1_weight=weight)(x[val])
        for rule in ['argmax','N1>=0.50']:
            result=metrics(y[val],p,rule)
            if rule=='argmax':
                assert abs(result['macro_F1']-float(old[label]['macro_F1']))<1e-8
                assert abs(result['N1_F1']-float(old[label]['N1_F1']))<1e-8
            rows.append(dict(dataset=name,arm=label,rule=rule,offline=ear,**result))
    csv_write(OUT/(name+'_reference.csv'),rows)
    print(name,[(r['arm'],r['AP']) for r in rows if r['rule']=='argmax'])

if __name__=='__main__':
    run(False)
    run(True)
