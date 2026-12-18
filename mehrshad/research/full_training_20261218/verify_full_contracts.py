"""Small regression checks for newly introduced cohort/input adapters."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
ROOT=Path(r'C:\0Me\EEG_Project');WORK=ROOT/'mehrshad/research/full_training_20261218'
sys.path.insert(0,str(WORK));sys.path.insert(0,str(ROOT/'mehrshad/research/n1_kd_20261216'))
from run_eesm23 import EarModel
import kd_pipeline as p
def main():
    p.seed(123);torch.set_num_threads(2)
    x=torch.randn(1,3,3,3000);mask=torch.tensor([[True,True,False]])
    for role in ['student','teacher']:
        model=EarModel(role).eval()
        with torch.no_grad():
            a,_=model(x,mask);z=x.clone();z[:,:,1:3 if role=='student' else 1,:]=float('nan') if role=='student' else 0
            if role=='teacher':z=x.clone();z[:,:,0,:]=float('nan')
            b,_=model(z,mask);torch.testing.assert_close(a[mask],b[mask]);assert torch.isfinite(a[mask]).all()
            padded=x.clone();padded[:,2]=float('nan');c,_=model(padded,mask);torch.testing.assert_close(a[mask],c[mask])
    split=json.loads((ROOT/'mehrshad/research/n1_kd_20261216/reports/subject_split_proposed.json').read_text())['splits']['ds005178'];assert [len(split[k]) for k in ['train','val','test']]==[6,2,2]
    assert set(split['train']).isdisjoint(split['val']) and set(split['train']).isdisjoint(split['test']) and set(split['val']).isdisjoint(split['test'])
    plan=json.loads((ROOT/'mehrshad/research/n1_kd_20261216/protocols/nested20_subject_folds.json').read_text())['folds'];assert len(plan)==20;outer=[]
    for fold in plan:
        a,b,c=[set(fold[k+'_subjects']) for k in ['train','val','test']];assert [len(a),len(b),len(c)]==[16,3,1] and not(a&b or a&c or b&c);outer.extend(c)
    assert len(set(outer))==20
    hashes=json.loads((ROOT/'mehrshad/docs/ostad_hashes_before.json').read_text());assert all(hashlib.sha256((ROOT/'Ostad'/k).read_bytes()).hexdigest()==v for k,v in hashes.items())
    p.save(WORK/'reports/contracts.json',dict(ear_student_independent_of_psg_eog=True,psg_teacher_independent_of_ear=True,padded_nan_ignored=True,eesm_subjects_disjoint_6_2_2=True,nested20_subjects_disjoint_16_3_1=True,each_outer_subject_exactly_once=True,ostad_unchanged=True));print('NEW CONTRACT CHECKS PASSED',flush=True)
if __name__=='__main__':main()
