"""Frozen retrospective comparison. Never use these test results to tune models."""
from pathlib import Path
import json,hashlib,gc,time
import numpy as np
import torch,joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sleep_pipeline as p
from benchmark_models import Architecture
from benchmark_classical import features
from benchmark_rich_classical import record_features, smooth
BASE=p.WORK/'runs/comprehensive_20261115'
OUT=BASE/'retrospective_test'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
@torch.no_grad()
def probabilities(model,ds,batch=16):
    model.eval();truth=[];probs=[]
    for x,a,y in p.loader(ds,batch):
        z=model(x.cuda(),a.cuda()).float().softmax(-1).cpu().numpy();y=y.numpy();mask=y>=0
        truth.append(y[mask]);probs.append(z[mask])
    return np.concatenate(truth),np.concatenate(probs)
def summarize(y,prob,subjects):
    pred=prob.argmax(1);result={'pooled':p.metrics(y,pred),'per_subject':{},'per_cohort':{}}
    for sid in sorted(set(subjects.tolist())):
        m=subjects==sid;result['per_subject'][sid]=p.metrics(y[m],pred[m])
    for cohort in ['SC','ST']:
        m=np.asarray([s.startswith(cohort) for s in subjects]);result['per_cohort'][cohort]=p.metrics(y[m],pred[m])
    return result
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'complete.json').exists():raise RuntimeError('Already evaluated; inspect saved results instead of retuning.')
    comp=json.loads((BASE/'comparison.json').read_text());assert len(comp)==12
    split=json.loads((p.WORK/'subject_split.json').read_text());groups={k:{r['subject'] for r in v} for k,v in split.items()}
    assert not(groups['train']&groups['test'] or groups['val']&groups['test'])
    # Train fixed classical comparators before accessing any test waveform.
    X,y=features(split['train']);V,vtruth=features(split['val']);classical=[]
    for method in ['ExtraTrees','LogisticRegression']:
        for alpha in [False,True]:
            name=method+('_alpha' if alpha else '_noalpha');n=X.shape[1] if alpha else X.shape[1]-3
            path=OUT/(name+'.joblib')
            if path.exists():model=joblib.load(path)
            else:
                model=ExtraTreesClassifier(n_estimators=200,min_samples_leaf=5,max_features='sqrt',class_weight='balanced',n_jobs=2,random_state=42) if method=='ExtraTrees' else make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=500,random_state=42))
                model.fit(X[:,:n],y);joblib.dump(model,path)
            classical.append(dict(name=name,alpha=alpha,features=n,path=str(path),sha256=sha(path),validation=p.metrics(vtruth,model.predict(V[:,:n]))))
    del X,y,V;gc.collect()
    members=[];families=set()
    for row in sorted(comp,key=lambda r:r['validation']['macro_f1'],reverse=True):
        if row['kind'] not in families:members.append(row['name']);families.add(row['kind'])
        if len(members)==3:break
    frozen=dict(neural=[dict(name=r['name'],checkpoint_sha256=sha(BASE/r['name']/'best.pt')) for r in comp],classical=classical,
                ensemble=dict(members=members,weights=[1/3]*3,selection='Top 3 distinct families by validation macro F1'),
                split_sha256=sha(p.WORK/'subject_split.json'),model_code_sha256=sha(p.WORK/'benchmark_models.py'),
                scope='Retrospective reuse of previously exposed test; no model/hyperparameter changes after this freeze.')
    rich=BASE/'rich_classical'
    richrows=json.loads((rich/'comparison.json').read_text());assert len(richrows)==4
    frozen['rich_models']={name:sha(rich/name) for name in ['ExtraTreesRich_noalpha.joblib','ExtraTreesRich_alpha.joblib','transition.json']}
    freeze=OUT/'frozen_protocol.json'
    if freeze.exists():assert json.loads(freeze.read_text())==frozen,'Frozen protocol changed.'
    else:p.save_json(freeze,frozen)
    # First test access in this benchmark happens only AFTER above freeze.
    folders={sid:[p.prepare(r) for r in split['test'] if r['subject']==sid] for sid in sorted(groups['test'])}
    all_results={};reference_truth=None;reference_subjects=None
    for row in comp:
        name=row['name'];predfile=OUT/(name+'.npz')
        if predfile.exists():
            a=np.load(predfile);truth=a['truth'];prob=a['prob'];subjects=a['subjects']
        else:
            ck=torch.load(BASE/name/'best.pt',map_location='cpu',weights_only=False)
            model=Architecture(row['kind'],row['alpha']);model.load_state_dict(ck['model']);model.cuda()
            truth=[];prob=[];subjects=[]
            for sid,fs in folders.items():
                yy,pp=probabilities(model,p.SleepSequences(fs,ck['stats']),16)
                truth.extend(yy.tolist());prob.extend(pp.tolist());subjects.extend([sid]*len(yy))
            truth=np.asarray(truth);prob=np.asarray(prob,dtype='float32');subjects=np.asarray(subjects)
            np.savez_compressed(predfile,truth=truth,prob=prob,subjects=subjects)
            del model,ck;gc.collect();torch.cuda.empty_cache()
        if reference_truth is None:reference_truth=truth;reference_subjects=subjects
        else:np.testing.assert_array_equal(truth,reference_truth);np.testing.assert_array_equal(subjects,reference_subjects)
        all_results[name]=summarize(truth,prob,subjects);p.save_json(OUT/'comparison.json',all_results)
        print('TEST',name,all_results[name]['pooled']['macro_f1'],flush=True)
    # Same record ordering as neural per-subject iteration.
    tests=[r for sid in sorted(groups['test']) for r in split['test'] if r['subject']==sid]
    T,truth=features(tests)
    np.testing.assert_array_equal(truth,reference_truth)
    for row in classical:
        model=joblib.load(row['path']);assert np.array_equal(model.classes_,np.arange(5))
        prob=model.predict_proba(T[:,:row['features']]);name=row['name']
        np.savez_compressed(OUT/(name+'.npz'),truth=truth,prob=prob,subjects=reference_subjects)
        all_results[name]=summarize(truth,prob,reference_subjects)
    transitions=np.asarray(json.loads((rich/'transition.json').read_text()))
    for alpha in [False,True]:
        name='ExtraTreesRich_'+('alpha' if alpha else 'noalpha')
        model=joblib.load(rich/(name+'.joblib'));n=next(r['features'] for r in richrows if r['name']==name)
        rr=[];tt=[];ss=[];decoded=[]
        for record in tests:
            v,t,ids=record_features(record);prob=model.predict_proba(v[:,:n])
            tt.extend(t.tolist());rr.extend(prob.tolist());decoded.extend(smooth(prob,transitions,ids).tolist());ss.extend([record['subject']]*len(t))
        tt=np.asarray(tt);rr=np.asarray(rr);ss=np.asarray(ss)
        np.testing.assert_array_equal(tt,reference_truth);np.testing.assert_array_equal(ss,reference_subjects)
        for suffix,pp in [('',rr),('_Viterbi',np.eye(5)[decoded])]:
            all_results[name+suffix]=summarize(tt,pp,ss)
            np.savez_compressed(OUT/(name+suffix+'.npz'),truth=tt,prob=pp,subjects=ss)
    ensemble=np.mean([np.load(OUT/(name+'.npz'))['prob'] for name in members],axis=0)
    all_results['Ensemble_top3_validation']=summarize(reference_truth,ensemble,reference_subjects)
    np.savez_compressed(OUT/'Ensemble_top3_validation.npz',truth=reference_truth,prob=ensemble,subjects=reference_subjects)
    p.save_json(OUT/'comparison.json',all_results)
    # Descriptive paired subject intervals; exploratory and not multiple-comparison-adjusted.
    delta={};rng=np.random.default_rng(42)
    for stem in ['tiny_code','deep_adapted','iit_adapted','seq2seq_adapted','spectral_gru','ours','ExtraTrees','LogisticRegression','ExtraTreesRich']:
        a=all_results[stem+'_alpha'];b=all_results[stem+'_noalpha'];ids=sorted(a['per_subject'])
        d=np.asarray([a['per_subject'][s]['macro_f1']-b['per_subject'][s]['macro_f1'] for s in ids]);boot=rng.choice(d,(10000,len(d)),replace=True).mean(1)
        delta[stem]=dict(pooled_macro_f1_delta=a['pooled']['macro_f1']-b['pooled']['macro_f1'],subject_mean_delta=float(d.mean()),subject_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),note='Exploratory, unadjusted intervals on previously exposed holdout.')
    p.save_json(OUT/'paired_alpha_deltas.json',delta)
    p.save_json(OUT/'complete.json',dict(models=len(all_results),subjects=len(groups['test']),epochs=len(reference_truth),freeze_sha256=sha(freeze),time=time.time(),test_is_fresh=False))
    print('FROZEN RETROSPECTIVE BENCHMARK COMPLETE',flush=True)
