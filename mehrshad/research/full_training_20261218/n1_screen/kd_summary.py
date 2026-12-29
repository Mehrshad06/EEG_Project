"""Check each saved scoring run and compare the same subjects, folds and seeds."""
from kd_inputs import REPORT, FOLDS, OUT, KD, json, np, sha
from inputs import HERE
import pandas as pd
from sklearn.metrics import precision_recall_curve, confusion_matrix, f1_score

def load_runs():
    records=[]
    checks=[]
    for name in FOLDS+['ear']:
        d=pd.read_csv(REPORT/(name+'_metrics.csv'))
        assert len(d)==(24 if name=='ear' else 52)
        d['P_at_R25']=np.nan
        for mode,df in d.groupby('mode'):
            with np.load(KD/(name+'_'+mode+'_scores.npz')) as z:
                y=z['truth']
                assert len(set(zip(z['record'],z['ids'])))==len(y)
                if mode=='offline':
                    agreement=(z['KD_archive_0'].argmax(1)==z['KD_CPU_0'].argmax(1)).mean()
                else:
                    agreement=None
                for (arm,seed),part in df.groupby(['arm','seed']):
                    prob=z[arm+'_'+str(seed)]
                    p,r,_=precision_recall_curve(y==1,prob[:,1])
                    ap=-np.dot(np.diff(r),p[:-1])
                    assert np.allclose(part.AP,ap,atol=1e-6)
                    d.loc[part.index,'P_at_R25']=p[np.flatnonzero(r>=.25)[-1]]
                    for row in part.itertuples():
                        pred=prob.argmax(1)
                        if row.rule!='argmax':
                            other=np.array([0,2,3,4])
                            pred=np.where(prob[:,1]>=.5,1,other[prob[:,other].argmax(1)])
                        c=confusion_matrix(y,pred,labels=range(5))
                        assert (row.TP,row.FP,row.FN)==(c[1,1],c[:,1].sum()-c[1,1],c[1].sum()-c[1,1])
                        bystage=2*c.diagonal()/(c.sum(1)+c.sum(0))
                        assert np.isclose(row.macro_F1,bystage.mean())
                        assert np.isclose(row.N1_F1,bystage[1])
                        for j,k in [(0,'W'),(2,'N2'),(4,'REM')]:
                            assert np.isclose(getattr(row,'pair_'+k),(c[j,1]+c[1,j])/(c[j].sum()+c[1].sum()))
                checks.append(dict(dataset=name,mode=mode,epochs=len(y),rows=len(df),
                                   people=np.unique(z['subject']).tolist(),agreement=agreement))
        assert d.P_at_R25.notna().all()
        records.append(d)
    (REPORT/'checks.json').write_text(json.dumps(dict(checks=checks,code={p.name:sha(p) for p in HERE.glob('kd_*.py')}),indent=2))
    return pd.concat(records,ignore_index=True)

def export(d,f):
    d.to_csv(REPORT/f,index=False,encoding='utf-8-sig',float_format='%.8f')

def main():
    runs=load_runs()
    assert not runs.duplicated(['dataset','mode','arm','seed','rule']).any()
    runs['cohort']=np.where(runs.dataset=='ear','EESM23','EDF20')
    export(runs,'runs.csv')
    fields=['AP','macro_F1','N1_F1','precision','recall','FP','P_at_R25','pair_N2','pair_REM','pair_W',
            'N1_to_N2','N2_to_N1','N1_to_REM','REM_to_N1','N1_to_W','W_to_N1']
    summary=runs.groupby(['cohort','mode','rule','arm'])[fields].mean().reset_index()
    export(summary,'summary.csv')
    delta=[]
    for (name,mode,rule),group in runs.groupby(['dataset','mode','rule']):
        baseline=group[group.seed==0].set_index('arm')
        for seed,rows in group[group.seed>0].groupby('seed'):
            table=pd.concat([baseline,rows.set_index('arm')])
            for a,b in [('D','B'),('T','B'),('D+T','B'),('D+T','D'),('D+T','KD_archive'),('D+T','KD_CPU'),('D','KD_archive')]:
                if b in table.index:
                    delta.append(dict(dataset=name,mode=mode,rule=rule,seed=seed,model=a,reference=b,
                                      **(table.loc[a,fields]-table.loc[b,fields]).to_dict()))
    export(pd.DataFrame(delta),'paired.csv')
    sub=pd.concat(pd.read_csv(REPORT/(f+'_subsets.csv')) for f in FOLDS+['ear'])
    sub['cohort']=np.where(sub.dataset=='ear','EESM23','EDF20')
    # Average seeds within fold and repeated folds within person before comparing individuals.
    per=sub.groupby(['cohort','mode','arm','rule','subset','dataset'])[list(set(fields)-{'P_at_R25'})].mean().reset_index()
    per=per.groupby(['cohort','mode','arm','rule','subset'])[[k for k in fields if k!='P_at_R25']].mean().reset_index()
    export(per,'subjects_and_boundaries.csv')
    ce=pd.read_csv(OUT/'all_runs.csv')
    ce=ce[(ce.path=='epoch')&ce.arm.isin(['B','D','T','D+T'])]
    pairs=runs[runs['mode']=='epoch'].merge(ce,on=['dataset','seed','rule','arm'],suffixes=('_KD','_CE'),validate='one_to_one')
    assert len(pairs)==96 and (pairs.n_KD==pairs.n_CE).all() and (pairs.true_N1_KD==pairs.true_N1_CE).all()
    for k in fields:
        if k!='P_at_R25':
            pairs[k+'_diff']=pairs[k+'_KD']-pairs[k+'_CE']
    export(pairs,'encoder_pairs.csv')
    print(summary[summary.rule=='argmax'].iloc[:,:11].round(4).to_string(index=False))

if __name__=='__main__':
    main()
