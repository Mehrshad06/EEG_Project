"""Descriptive ranking comparison at the original model's TP count in each fold."""
from kd_inputs import REPORT, KD, FOLDS, np
import pandas as pd

results=[]
for fold in FOLDS:
    with np.load(KD/(fold+'_offline_scores.npz')) as z:
        positive=z['truth']==1
        chosen=z['KD_archive_0'].argmax(1)==1
        target=int((positive&chosen).sum())
        assert target>0
        for key in z.files:
            if key in ['truth','subject','record','ids','boundary']:
                continue
            model,seed=key.rsplit('_',1)
            p=z[key][:,1]
            order=np.argsort(-p,kind='stable')
            index=np.flatnonzero(positive[order])[target-1]
            selection=p>=p[order[index]]
            tp=int(positive[selection].sum())
            fp=int(selection.sum()-tp)
            assert tp==target,'A tie prevents exact matched sensitivity'
            results.append(dict(fold=fold,model=model,seed=int(seed),TP=target,
                                recall=target/positive.sum(),precision=target/(target+fp),FP=fp))
df=pd.DataFrame(results)
df.to_csv(REPORT/'matched_recall.csv',index=False,encoding='utf-8-sig')
print(df.groupby('model')[['TP','FP','precision','recall']].mean().round(4))
print(df.pivot_table(index='fold',columns='model',values='FP').round(2))
