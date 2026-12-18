"""Ear-only student / paired PSG teacher, all nights grouped by subject.
Uses fixed 6/2/2 subject split from 2026-12-16, no EDF model selection from EESM test.
"""
from pathlib import Path
import sys,json,argparse,ast,gc,time,inspect
import numpy as np
import torch
ROOT=Path(r'C:\0Me\EEG_Project');OLD=ROOT/'mehrshad/research/n1_kd_20261216';WORK=ROOT/'mehrshad/research/full_training_20261218';DATA=ROOT/'mehrshad/data/eesm'
sys.path.insert(0,str(OLD))
import kd_pipeline as p
import train_corrected_kd as runner
from groupnorm_adapter import GroupNormModel
ARMS=['teacher','student_ce','student_kd']
class EarModel(GroupNormModel):
    def forward(self,x,mask):
        # teacher receives scalp EEG and EOG only; student only ear EEG.
        selected=x[:,:,1:3,:] if self.role=='teacher' else x[:,:,:1,:]
        return super().forward(selected,mask)
def prepare(record):
    folder=Path(record['prepared']);assert (folder/'complete_v4.json').exists();return folder
def stats(records):
    total=np.zeros(3);square=np.zeros(3);count=0;labels=np.zeros(5,dtype='int64')
    for r in records:
        f=prepare(r);x=np.load(f/'x.npy',mmap_mode='r');y=np.load(f/'y.npy');labels+=np.bincount(y,minlength=5)
        for start in range(0,len(x),64):
            a=np.asarray(x[start:start+64],dtype='float64');total+=a.sum((0,2));square+=(a*a).sum((0,2));count+=a.shape[0]*3000
    mu=total/count;sd=np.sqrt(np.maximum(square/count-mu*mu,1e-8));assert np.all(labels>0)
    return dict(mean=mu.tolist(),std=sd.tolist(),class_counts=labels.tolist(),class_weights=[1,2,1,1,1],fit='EESM23 TRAIN subjects only')
class Sequences(p.Sequences):
    def __getitem__(self,i):
        rec,start,end=self.items[i];xx,yy=self.arrays[rec];x=np.zeros((self.sequence,3,3000),dtype='float32');y=np.full(self.sequence,-100,dtype='int64');x[:end-start]=(xx[start:end]-self.mean)/self.std;y[:end-start]=yy[start:end];return torch.from_numpy(x),torch.from_numpy(y)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=40);parser.add_argument('--patience',type=int,default=8);parser.add_argument('--batch',type=int,default=2);args=parser.parse_args()
    assert (WORK/'eesm23_prepared.json').exists(),'Prepare all20 paired nights first'
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.65);p.seed(20261218)
    p.WORK=WORK;p.prepare=prepare;p.Sequences=Sequences;p.Model=EarModel
    # Reuse audited training including atomic RNG/optimizer/scaler checkpoints.
    # Augmentation channel count is generalized, every other statement unchanged.
    source=inspect.getsource(runner.train);assert '(len(x),1,2,1)' in source
    exec(compile(source.replace('(len(x),1,2,1)','(len(x),1,x.shape[2],1)'),str(Path(__file__))+'::train','exec'),runner.__dict__)
    splitids=json.loads((OLD/'reports/subject_split_proposed.json').read_text())['splits']['ds005178'];split={}
    for group,subjects in splitids.items():
        rows=[]
        for subject in subjects:
            for f in sorted((DATA/'processed/ds005178'/subject).glob('*/complete_v4.json')):
                rows.append(dict(subject=subject,record=subject+'_'+f.parent.name,prepared=str(f.parent)))
        assert all(any(r['subject']==s for r in rows) for s in subjects),f'No usable nights for an assigned {group} subject; do not silently resplit';split[group]=rows
    groups=[set(r['subject'] for r in split[g]) for g in split];assert all(not groups[i]&groups[j] for i in range(3) for j in range(i))
    base=WORK/'runs/eesm23';base.mkdir(parents=True,exist_ok=True)
    input_hashes={r['record']:{name:p.digest(Path(r['prepared'])/name) for name in ['x.npy','y.npy','ids.npy','complete_v4.json']} for group in split.values() for r in group}
    protocol=dict(split=split,args=vars(args),arms=ARMS,source_sha256={str(f.relative_to(ROOT)):p.digest(f) for f in [Path(__file__),WORK/'prepare_eesm23.py',OLD/'kd_pipeline.py',OLD/'train_corrected_kd.py',OLD/'groupnorm_adapter.py',OLD/'provided_architecture.py']},normalization='GroupNorm and training-channel mean/std',teacher_inputs=['C4-M1, fallback C3-M2 by finite-signal QC only','EOGr-EOGl'],student_inputs=['RT-LT'],selection='validation MF1 only; fixed architecture and objective; compare all arms after freezing',seed=20261218,cohort='EESM23 only, no EESM19 cross-study identity ambiguity',scope='from scratch; previously inspected sub001 in TRAIN, no EESM model test previously used')
    f=base/'protocol.json'
    protocol['prepared_input_sha256']=input_hashes
    if f.exists():assert json.loads(f.read_text())==protocol
    else:p.save(f,protocol)
    st=stats(split['train']);p.save(base/'train_stats.json',st);a=argparse.Namespace(run='eesm23',epochs=args.epochs,patience=args.patience,batch=args.batch,seed=20261218);teacher=None;rows=[]
    for arm in ARMS:
        if arm=='student_kd':
            ck=torch.load(base/'teacher/best.pt',map_location='cpu',weights_only=False);teacher=p.Model('teacher').cuda();teacher.load_state_dict(ck['model']);teacher.eval();teacher.requires_grad_(False)
        rows.append(runner.train(arm,split,st,a,teacher));p.save(base/'validation_comparison.json',rows)
    del teacher;gc.collect();torch.cuda.empty_cache()
    freeze=dict(protocol_sha256=p.digest(f),checkpoints={arm:p.digest(base/arm/'best.pt') for arm in ARMS},selected_student=max([r for r in rows if r['name']!='teacher'],key=lambda r:r['best']['validation']['macro_f1'])['name'])
    ff=base/'frozen_test.json'
    if ff.exists():assert json.loads(ff.read_text())==freeze
    else:p.save(ff,freeze)
    for arm in ARMS:
        dest=base/arm/'test_result.json'
        if dest.exists():continue
        ck=torch.load(base/arm/'best.pt',map_location='cpu',weights_only=False);model=p.Model(ck['role']).cuda();model.load_state_dict(ck['model']);pred=p.predict(model,split['test'],st);np.savez_compressed(base/arm/'test_predictions.npz',**pred);m=p.metrics(pred['truth'],pred['prob'].argmax(1));p.save(dest,dict(metrics=m,per_subject={sid:p.metrics(pred['truth'][pred['subjects']==sid],pred['prob'][pred['subjects']==sid].argmax(1)) for sid in sorted(set(pred['subjects']))}));del model;gc.collect();torch.cuda.empty_cache();print('EESM23 TEST',arm,m,flush=True)
    p.save(base/'complete.json',dict(models=3,test_subjects=2,test_nights=len(split['test']),all_nights={k:len(v) for k,v in split.items()},finished=time.time()));print('EESM23 TRAINING AND FROZEN TEST COMPLETE',flush=True)
if __name__=='__main__':main()
