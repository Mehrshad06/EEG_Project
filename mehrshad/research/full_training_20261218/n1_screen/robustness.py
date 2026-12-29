"""Two extra seeds, four small shared heads each, no new encoders or GPU jobs."""
import screen as s
from screen import np, OUT, ARMS, csv_write, StandardScaler, softmax, metrics, fit_head
import csv

def check(name):
    h,delta,dyn,y,valid,tr,edge,ids,sid,rec,group=s.data(name)
    train=group=='train'
    val=group=='val'
    x=np.c_[h,delta,dyn].astype('float32')
    x=StandardScaler().fit(x[train]).transform(x).clip(-8,8)
    # The three frozen logistic decisions are deterministic and shared.
    pairs=[]
    for k in s.PAIRS:
        use=train&np.isin(y,[1,k])
        m=s.LogisticRegression(C=.01,max_iter=600).fit(x[use,:256],y[use]==1)
        pairs.append(m.decision_function(x[val,:256]))
    odds=np.stack(pairs,axis=1)
    rows=[]
    for seed in [434,435]:
        s.SEED=seed
        for d in [False,True]:
            a=x.copy()
            if not d:
                a[:,512:]=0
            for t in [False,True]:
                z=fit_head(a,y,valid,tr,train,t)[:,:5]
                for specialist in [False,True]:
                    model='+'.join(n for n,on in zip('DST',[d,specialist,t]) if on) or 'B'
                    f=z.copy()
                    if specialist:
                        f[:,1]+=.5*(odds-(z[:,1,None]-z[:,list(s.PAIRS)])).mean(axis=1)
                    for rule in ['argmax','N1>=0.50']:
                        rows.append(dict(dataset=name,arm=model,seed=seed,rule=rule,**metrics(y[val],softmax(f,axis=1),rule)))
        print(name,seed,flush=True)
    csv_write(OUT/(name+'_repeats.csv'),rows)

if __name__=='__main__':
    for name in ['ear','fold01','fold02','fold03']:
        check(name)
