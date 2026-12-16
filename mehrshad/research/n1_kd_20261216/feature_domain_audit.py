"""Complete time/frequency feature study using TRAIN/VALIDATION only.
No old/new test waveform or test score is opened by this script.
"""
from pathlib import Path
import argparse,json,time,gc
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score,accuracy_score,cohen_kappa_score,make_scorer
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[3]);args=parser.parse_args();base=args.project/'mehrshad/sleep_staging';old=base/'runs/feature_research_20261116';work=args.project/'mehrshad/research/n1_kd_20261216';out=work/'reports';out.mkdir(exist_ok=True);runs=work/'runs/feature_domain_validation';runs.mkdir(exist_ok=True)
    split=json.loads((base/'subject_split.json').read_text());names=json.loads((old/'feature_dictionary.json').read_text())['names']
    def collect(key):
        xx=[];yy=[]
        for record in split[key]:
            with np.load(old/'features'/(Path(record['path']).stem+'.npz')) as z:xx.append(z['X']);yy.append(z['y'])
        return np.concatenate(xx),np.concatenate(yy)
    X,y=collect('train');V,t=collect('val');rows=[]
    for group,cols in [('time_only',np.arange(8)),('frequency_only',np.arange(8,26)),('combined_base',np.arange(26))]:
        for method in ['RandomForest','XGBoost','LinearSVM']:
            name=group+'_'+method;file=runs/(name+'.json')
            if file.exists():rows.append(json.loads(file.read_text()));continue
            start=time.time()
            if group=='combined_base':model=joblib.load(old/('base_none_'+method)/'model.joblib')
            else:
                if method=='RandomForest':model=RandomForestClassifier(n_estimators=200,min_samples_leaf=5,max_features='sqrt',bootstrap=True,max_samples=.7,class_weight='balanced',n_jobs=2,random_state=42)
                elif method=='XGBoost':model=XGBClassifier(n_estimators=250,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.8,tree_method='hist',device='cpu',n_jobs=2,random_state=42,eval_metric='mlogloss')
                else:model=make_pipeline(StandardScaler(),LinearSVC(C=1,class_weight='balanced',dual='auto',max_iter=5000,random_state=42))
                model.fit(X[:,cols],y,**({'sample_weight':compute_sample_weight('balanced',y)} if method=='XGBoost' else {}));joblib.dump(model,runs/(name+'.joblib'))
            pred=model.predict(V[:,cols]);row=dict(name=name,group=group,method=method,features=[names[i] for i in cols],n_features=len(cols),validation=dict(accuracy=float(accuracy_score(t,pred)),macro_f1=float(f1_score(t,pred,labels=range(5),average='macro',zero_division=0)),kappa=float(cohen_kappa_score(t,pred))),seconds=time.time()-start,test_access=False,combined_model_reused=group=='combined_base');file.write_text(json.dumps(row,indent=2),encoding='utf-8');rows.append(row);print(name,row['validation']['macro_f1'],flush=True);del model;gc.collect()
    (out/'feature_domain_validation.json').write_text(json.dumps(dict(rows=rows,scope='Old fixed64train/16validation subject split; development only,no test evaluation or new selection from old holdout'),indent=2),encoding='utf-8')
    file=out/'feature_permutation_importance.json'
    if not file.exists():
        indices=np.arange(len(t));indices,_=train_test_split(indices,train_size=min(10000,len(t)-1),stratify=t,random_state=42);model=joblib.load(old/'all_none_XGBoost/model.joblib');scorer=make_scorer(f1_score,labels=range(5),average='macro',zero_division=0);result=permutation_importance(model,V[indices],t[indices],scoring=scorer,n_repeats=3,random_state=42,n_jobs=1)
        importance=[dict(feature=name,mean_macro_f1_drop=float(result.importances_mean[i]),repeat_sd=float(result.importances_std[i]),raw=result.importances[i].tolist()) for i,name in enumerate(names)];importance.sort(key=lambda r:r['mean_macro_f1_drop'],reverse=True);file.write_text(json.dumps(dict(rows=importance,validation_epochs=len(indices),repeats=3,model='Frozen all_none_XGBoost',scope='Descriptive validation-only model dependence; correlations can mask importance; SD across permutations is not population CI; no causal claim or test tuning'),indent=2),encoding='utf-8')
    importance=json.loads(file.read_text())['rows'];fig,axes=plt.subplots(1,2,figsize=(13,5));groups=['time_only','frequency_only','combined_base']
    for i,method in enumerate(['RandomForest','XGBoost','LinearSVM']):axes[0].bar(np.arange(3)+(i-1)*.24,[next(r['validation']['macro_f1'] for r in rows if r['group']==g and r['method']==method)*100 for g in groups],width=.24,label=method)
    axes[0].set_xticks(range(3),['Time only','Frequency only','Combined']);axes[0].set_ylabel('Validation macro-F1 (%)');axes[0].set_ylim(0,85);axes[0].legend(fontsize=8);top=importance[:12];axes[1].barh([r['feature'] for r in top][::-1],[r['mean_macro_f1_drop']*100 for r in top][::-1],color='#518cac');axes[1].set_xlabel('Validation macro-F1 drop (percentage points)');axes[1].set_title('Permutation importance; correlated features');fig.tight_layout();fig.savefig(out/'feature_domain_importance.png',dpi=160);plt.close(fig);print('FEATURE DOMAIN AUDIT COMPLETE',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
