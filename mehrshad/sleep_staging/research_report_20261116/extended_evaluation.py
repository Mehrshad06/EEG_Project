"""Freeze development choices, then one retrospective comparison on reused holdout."""
from pathlib import Path
import json,sys,hashlib,subprocess,gc,time
import numpy as np
import torch,joblib
import sleep_pipeline as p
import fusion_research as fusion
from benchmark_models import Architecture
from feature_research import feature_record,OUT as FEATURE
from evaluate_benchmark import probabilities,summarize
from kaggle_feature_baseline import decode
BASE=p.WORK/'runs/comprehensive_20261115';OUT=p.WORK/'runs/research_extension_20261116';OUT.mkdir(exist_ok=True)

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def layout(records):
    truth=[];sid=[];rid=[];ids=[]
    for r in records:
        stem=Path(r['path']).stem;f=p.CACHE/stem;y=np.load(f/'y.npy');epoch=np.load(f/'epoch.npy');m=y>=0
        truth.extend(y[m]);ids.extend(epoch[m]);sid.extend([r['subject']]*sum(m));rid.extend([stem]*sum(m))
    return tuple(map(np.asarray,[truth,sid,rid,ids]))
def segments(rid,ids):
    edges=np.r_[0,np.flatnonzero((rid[1:]!=rid[:-1])|(np.diff(ids)!=1))+1,len(ids)]
    return list(zip(edges[:-1],edges[1:]))
def train_transition(records):
    y,sid,rid,ids=layout(records);A=np.ones((5,5));pi=np.ones(5);counts=np.bincount(y,minlength=5)+1
    for lo,hi in segments(rid,ids):np.add.at(A,(y[lo:hi-1],y[lo+1:hi]),1);pi[y[lo]]+=1
    return A/A.sum(1,keepdims=True),pi/pi.sum(),counts/counts.sum()
def temporal(prob,rid,ids,A,pi,prior,cfg):
    if cfg['method']=='raw':return prob.copy()
    result=np.zeros_like(prob)
    for lo,hi in segments(rid,ids):
        z=prob[lo:hi]
        if cfg['method']=='hmm':
            emission=np.log(np.maximum(z,1e-10))-cfg['prior_correction']*np.log(prior)
            # Normalized A is raised via log-weight in dynamic programming.
            weight=cfg['transition_weight'];back=[];score=np.log(pi)+emission[0]
            for row in emission[1:]:
                scores=score[:,None]+weight*np.log(A);b=scores.argmax(0);back.append(b);score=scores[b,np.arange(5)]+row
            path=[int(score.argmax())]
            for b in back[::-1]:path.append(int(b[path[-1]]))
            result[lo:hi]=np.eye(5)[path[::-1]] # hard decoded path, not calibrated probabilities
        else:
            radius=cfg['window']//2
            for i in range(len(z)):
                if cfg['method']=='causal_mean':avg=z[max(0,i-cfg['window']+1):i+1].mean(0)
                else:avg=z[max(0,i-radius):min(len(z),i+radius+1)].mean(0)
                if cfg['method']=='entropy_blend':
                    uncertainty=float(-(z[i]*np.log(np.maximum(z[i],1e-10))).sum()/np.log(5));avg=(1-uncertainty)*z[i]+uncertainty*avg
                result[lo+i]=avg
    return result

def val_probability(row,split):
    name=row['name'];dest=OUT/(name+'_validation.npz')
    if dest.exists():return np.load(dest)['prob']
    saved=fusion.OUT/name/'validation_predictions.npz'
    if 'kind' not in row and saved.exists():
        z=np.load(saved);np.testing.assert_array_equal(z['truth'],layout(split['val'])[0]);np.savez_compressed(dest,truth=z['truth'],prob=z['prob']);return z['prob']
    if 'kind' in row:
        ck=torch.load(BASE/name/'best.pt',map_location='cpu',weights_only=False);model=Architecture(row['kind'],row['alpha']).cuda();model.load_state_dict(ck['model']);yy,prob=probabilities(model,p.SleepSequences([p.CACHE/Path(r['path']).stem for r in split['val']],ck['stats']))
    else:
        ck=torch.load(fusion.OUT/name/'best.pt',map_location='cpu',weights_only=False);model=fusion.Fusion(ck['config']['mode'],ck['config']['alpha']).cuda();model.load_state_dict(ck['model']);yy,prob=fusion.predict(model,fusion.Sequences(split['val'],ck['stats'],ck['config']['sequence']))
    expected=layout(split['val'])[0];np.testing.assert_array_equal(yy,expected);np.savez_compressed(dest,truth=yy,prob=prob);del model;gc.collect();torch.cuda.empty_cache();return prob

def main():
    if (OUT/'complete.json').exists():print('Already complete; use saved report');return
    assert (fusion.OUT/'complete.json').exists() and (FEATURE/'complete.json').exists()
    # Remaining seed repeats report validation only and cannot change tested
    # seed42 models or their selection rule. Their fixed plan is included in freeze.
    seed_plan=p.WORK/'runs/comprehensive_robustness_20261115/plan.json'
    assert read(seed_plan)['seeds']==[42,43,44]
    split=read(p.WORK/'subject_split.json');full=read(BASE/'comparison.json');fresh=read(fusion.OUT/'comparison.json');classical=read(FEATURE/'comparison.json')
    chosen=max(full+fresh,key=lambda r:r['validation']['macro_f1']);prob=val_probability(chosen,split);y,sid,rid,ids=layout(split['val']);A,pi,prior=train_transition(split['train'])
    candidates=[dict(method='raw'),dict(method='mean',window=3),dict(method='mean',window=5),dict(method='entropy_blend',window=3),dict(method='causal_mean',window=3)]+[dict(method='hmm',transition_weight=w,prior_correction=b) for w in [.25,.5,1] for b in [0,.5,1]]
    val=[]
    for cfg in candidates:
        pr=temporal(prob,rid,ids,A,pi,prior,cfg);val.append(dict(config=cfg,validation=p.metrics(y,pr.argmax(1))))
    hmm=max([r for r in val if r['config']['method']=='hmm'],key=lambda r:r['validation']['macro_f1']);mean=max([r for r in val if r['config']['method']=='mean'],key=lambda r:r['validation']['macro_f1'])
    post=[dict(name='base_raw',config=dict(method='raw')),dict(name='base_HMM',config=hmm['config']),dict(name='base_mean',config=mean['config']),dict(name='base_entropy_blend',config=dict(method='entropy_blend',window=3)),dict(name='base_causal_mean',config=dict(method='causal_mean',window=3))]
    frozen=dict(selected_base=chosen['name'],temporal_candidates=val,selected_post=post,A=A.tolist(),pi=pi.tolist(),prior=prior.tolist(),referral_threshold=float(np.quantile(prob.max(1),.2)),classical_models={r['name']:sha(FEATURE/r['name']/'model.joblib') for r in classical},fusion_models={r['name']:sha(fusion.OUT/r['name']/'best.pt') for r in fresh},encoders=read(fusion.OUT/'protocol.json')['encoders'],split_sha256=sha(p.WORK/'subject_split.json'),seed_validation_plan_sha256=sha(seed_plan),code_sha256={n:sha(p.WORK/n) for n in ['extended_evaluation.py','fusion_research.py','feature_research.py']},scope='Retrospective reused holdout; all tested choices frozen before this extension test access; no further tuning allowed. Prespecified validation-only seed repetitions may still finish, without affecting any tested choice.',hmm_note='Hybrid NN-HMM with approximate posterior/prior emissions and validation-selected transition scaling; weighted CE probabilities need not be calibrated posteriors; hard Viterbi paths are not probabilities')
    freeze=OUT/'frozen_protocol.json'
    if freeze.exists():assert read(freeze)==frozen,'Frozen choices changed'
    else:p.save_json(freeze,frozen)
    # The original benchmark also writes its own model hash freeze before test.
    if not (BASE/'retrospective_test/complete.json').exists():subprocess.run([sys.executable,str(p.WORK/'evaluate_benchmark.py')],check=True)
    tests=[r for subject in sorted({r['subject'] for r in split['test']}) for r in split['test'] if r['subject']==subject];ty,ts,tr,ti=layout(tests);results={}
    for row in classical:
        name=row['name'];dest=OUT/(name+'.npz')
        if dest.exists():a=np.load(dest);pred=a['pred'];np.testing.assert_array_equal(a['truth'],ty)
        else:
            model=joblib.load(FEATURE/name/'model.joblib');yy=[];pred=[]
            for record in tests:
                v,t,_=feature_record(record);pred.extend(model.predict(v[:,row['selected']]));yy.extend(t)
            np.testing.assert_array_equal(yy,ty);pred=np.asarray(pred);np.savez_compressed(dest,truth=ty,pred=pred,subjects=ts)
        results[name]=summarize(ty,np.eye(5)[pred],ts);p.save_json(OUT/'classical_test.json',results)
    fusion.extract(tests)
    fusion_results={}
    for row in fresh:
        name=row['name'];dest=OUT/(name+'.npz')
        if dest.exists():a=np.load(dest);pp=a['prob'];np.testing.assert_array_equal(a['truth'],ty)
        else:
            ck=torch.load(fusion.OUT/name/'best.pt',map_location='cpu',weights_only=False);model=fusion.Fusion(ck['config']['mode'],ck['config']['alpha']).cuda();model.load_state_dict(ck['model']);yy,pp=fusion.predict(model,fusion.Sequences(tests,ck['stats'],ck['config']['sequence']));np.testing.assert_array_equal(yy,ty);np.savez_compressed(dest,truth=ty,prob=pp,subjects=ts);del model;gc.collect();torch.cuda.empty_cache()
        fusion_results[name]=summarize(ty,pp,ts)
    p.save_json(OUT/'fusion_test.json',fusion_results)
    name=chosen['name'];path=OUT/(name+'.npz') if any(r['name']==name for r in fresh) else BASE/'retrospective_test'/(name+'.npz');base=np.load(path)['prob'];postresults={}
    for row in post:
        pp=temporal(base,tr,ti,A,pi,prior,row['config']);postresults[row['name']]=dict(config=row['config'],**summarize(ty,pp,ts));np.savez_compressed(OUT/(row['name']+'.npz'),truth=ty,prob=pp,subjects=ts)
    p.save_json(OUT/'temporal_test.json',postresults)
    # Exploratory paired people intervals for same-base corrections, not epoch bootstrap.
    intervals={};rng=np.random.default_rng(42);reference=postresults['base_raw']['per_subject']
    for name,row in postresults.items():
        delta=np.array([row['per_subject'][s]['macro_f1']-reference[s]['macro_f1'] for s in sorted(reference)]);boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(1);intervals[name]=dict(subject_mean_delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),note='descriptive, unadjusted; reused holdout')
    p.save_json(OUT/'temporal_intervals.json',intervals)
    conf=base.max(1);pred=base.argmax(1);ece=0
    for lo in np.arange(0,1,.1):
        m=(conf>=lo)&(conf<(lo+.1) if lo<.9 else conf<=1)
        if m.any():ece+=m.mean()*abs((pred[m]==ty[m]).mean()-conf[m].mean())
    retained=conf>=frozen['referral_threshold'];p.save_json(OUT/'confidence.json',dict(ECE10=float(ece),NLL=float(-np.log(np.maximum(base[np.arange(len(ty)),ty],1e-10)).mean()),all_epochs=len(ty),retained_coverage=float(retained.mean()),retained=p.metrics(ty[retained],pred[retained]),note='threshold from validation confidence only; retained metrics not comparable to full coverage'))
    p.save_json(OUT/'complete.json',dict(classical=len(results),fusion=len(fusion_results),temporal=len(postresults),selected_base=chosen['name'],test_is_fresh=False,freeze_sha256=sha(freeze)));print('EXTENDED FROZEN EVALUATION COMPLETE',flush=True)

if __name__=='__main__':main()
