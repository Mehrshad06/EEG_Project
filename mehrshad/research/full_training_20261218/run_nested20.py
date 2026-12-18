"""Prespecified subject-nested CV, no hyperparameter selection from outer scores."""
from pathlib import Path
import sys,json,argparse,gc,time,os,traceback
import numpy as np
import torch
ROOT=Path(r'C:\0Me\EEG_Project');OLD=ROOT/'mehrshad/research/n1_kd_20261216'
sys.path.insert(0,str(OLD))
import kd_pipeline as p
import train_corrected_kd as runner
from groupnorm_adapter import GroupNormModel
WORK=ROOT/'mehrshad/research/full_training_20261218'
ARMS=['teacher','student_ce','student_kd']
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=40);parser.add_argument('--patience',type=int,default=8);parser.add_argument('--batch',type=int,default=2);args=parser.parse_args()
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.65);p.seed(20261218);p.WORK=WORK;p.Model=GroupNormModel
    base=WORK/'runs/nested20';base.mkdir(parents=True,exist_ok=True)
    plan=json.loads((OLD/'protocols/nested20_subject_folds.json').read_text());records=p.inventory()
    source={str(f.relative_to(ROOT)):p.digest(f) for f in [Path(__file__),OLD/'kd_pipeline.py',OLD/'train_corrected_kd.py',OLD/'provided_architecture.py',OLD/'groupnorm_adapter.py']}
    protocol=dict(arms=ARMS,normalization='GroupNorm',epochs=args.epochs,patience=args.patience,batch=args.batch,plan=plan,source=source,selection='inner validation MF1 only; fixed architectures; all folds trained before outer evaluation',test_fresh=False,note='Previously exposed EDF20 cohort; nested CV is not an external independent dataset; max40 epochs with early stopping')
    dest=base/'protocol.json'
    if dest.exists():assert json.loads(dest.read_text())==protocol,'Protocol drift'
    else:p.save(dest,protocol)
    for fold in plan['folds']:
        k=fold['fold'];name=f'nested20/fold{k:02d}';folder=WORK/'runs'/name
        split={s:[r for r in records if r['subject'] in fold[s+'_subjects']] for s in ['train','val','test']}
        groups=[set(r['subject'] for r in split[s]) for s in split];assert all(not groups[i]&groups[j] for i in range(3) for j in range(i))
        p.save(folder/'split.json',split);stats=p.training_stats(split['train']);p.save(folder/'train_stats.json',stats)
        a=argparse.Namespace(run=name,epochs=args.epochs,patience=args.patience,batch=args.batch,seed=20261218+k)
        teacher=None
        for arm in ARMS:
            if (folder/arm/'complete.json').exists():continue
            if arm=='student_kd':
                ck=torch.load(folder/'teacher/best.pt',map_location='cpu',weights_only=False);teacher=p.Model('teacher').cuda();teacher.load_state_dict(ck['model']);teacher.eval();teacher.requires_grad_(False)
            print('TRAIN FOLD',k,arm,flush=True);runner.train(arm,split,stats,a,teacher)
            del teacher;teacher=None;gc.collect();torch.cuda.empty_cache()
        p.save(folder/'train_complete.json',dict(fold=k,arms=ARMS,test_access=False));p.save(base/'progress.json',dict(stage='training',completed_fold=k,total_folds=20,updated=time.time()))
    frozen=dict(protocol_sha256=p.digest(dest),checkpoints={f'{f["fold"]:02d}/{arm}':p.digest(base/f'fold{f["fold"]:02d}'/arm/'best.pt') for f in plan['folds'] for arm in ARMS})
    ff=base/'frozen_all_folds.json'
    if ff.exists():assert json.loads(ff.read_text())==frozen
    else:p.save(ff,frozen)
    for fold in plan['folds']:
        folder=base/f'fold{fold["fold"]:02d}';stats=json.loads((folder/'train_stats.json').read_text());split=json.loads((folder/'split.json').read_text())
        for arm in ARMS:
            dest=folder/arm/'outer_result.json'
            if dest.exists():continue
            ck=torch.load(folder/arm/'best.pt',map_location='cpu',weights_only=False);model=p.Model(ck['role']).cuda();model.load_state_dict(ck['model']);a=p.predict(model,split['test'],stats);np.savez_compressed(folder/arm/'outer_predictions.npz',**a);m=p.metrics(a['truth'],a['prob'].argmax(1));p.save(dest,dict(fold=fold['fold'],test_subject=fold['test_subjects'],metrics=m,checkpoint_sha256=frozen['checkpoints'][f'{fold["fold"]:02d}/{arm}']));del model;gc.collect();torch.cuda.empty_cache();print('OUTER FOLD',fold['fold'],arm,m['macro_f1'],flush=True)
    p.save(base/'complete.json',dict(folds=20,models=60,outer_test_subjects=20,finished=time.time()));print('ALL 20 FOLDS COMPLETE',flush=True)
if __name__=='__main__':main()
