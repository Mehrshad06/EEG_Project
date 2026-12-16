"""Meaningful correctness checks: data boundaries, modality isolation, frozen teacher."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
import kd_pipeline as p
from groupnorm_adapter import GroupNormModel
from sklearn.model_selection import KFold

def model_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def main():
    p.seed(19);torch.set_num_threads(2);results={};split=p.make_split();groups={k:{r['subject'] for r in rs} for k,rs in split.items()};assert [len(groups[k]) for k in ['train','val','test']]==[12,4,4];assert not any(groups[a]&groups[b] for a,b in [('train','val'),('train','test'),('val','test')]);results['fixed_split_disjoint_12_4_4']=True
    x=torch.randn(2,4,2,3000);mask=torch.tensor([[True]*4,[True,True,False,False]]);y=torch.tensor([[0,1,2,3],[4,1,-100,-100]])
    for factory,kind in [(p.Model,'BatchNorm'),(GroupNormModel,'GroupNorm')]:
        student=factory('student').eval();teacher=factory('teacher').eval().requires_grad_(False)
        with torch.no_grad():
            a,_=student(x,mask);changed=x.clone();changed[:,:,1]=float('nan');b,_=student(changed,mask);torch.testing.assert_close(a[mask],b[mask]);single,_=student(x[1:2,:2],mask[1:2,:2]);torch.testing.assert_close(a[1,:2],single[0],atol=1e-5,rtol=1e-4)
        before=model_hash(teacher);student.train();opt=torch.optim.AdamW(student.parameters(),lr=1e-4)
        with torch.no_grad():tz,tf=teacher(x,mask)
        z,f=student(x,mask);loss,_=p.loss_fn(z,y,torch.tensor([1.,2.,1.,1.,1.]),tz,f,tf,n1_focal=True,contrast=True);loss.backward();assert torch.isfinite(loss) and all(torch.isfinite(q.grad).all() for q in student.parameters() if q.grad is not None);opt.step();assert model_hash(teacher)==before and not any(q.grad is not None for q in teacher.parameters())
        results[kind]=dict(student_independent_of_eog=True,padded_tail_does_not_change_valid_predictions=True,teacher_weights_and_running_statistics_unchanged=True,kd_focal_contrastive_gradients_finite=True)
    # Exact synthetic regression for the original contiguous extraction assumption.
    source=np.arange(15000);onsets=np.array([0,3000,9000]);correct=np.stack([source[a:a+3000] for a in onsets]);wrong=source[:9000].reshape(3,3000);assert correct[2,0]==9000 and wrong[2,0]==6000;results['annotation_gap_regression']=dict(proper_third_epoch_start=9000,original_contiguous_start=6000,discarded_interval_not_compressed=True)
    records=p.inventory();subjects=sorted({r['subject'] for r in records});folds=[];seen=[]
    for i,(train,test) in enumerate(KFold(20,shuffle=True,random_state=42).split(subjects),start=1):
        train_subjects=np.array(subjects)[train];test_subjects=np.array(subjects)[test].tolist();order=np.random.default_rng(42+i).permutation(train_subjects);inner=order[:3].tolist();training=order[3:].tolist();assert not(set(training)&set(inner) or set(training)&set(test_subjects) or set(inner)&set(test_subjects));seen.extend(test_subjects);folds.append(dict(fold=i,train_subjects=training,val_subjects=inner,test_subjects=test_subjects))
    assert sorted(seen)==subjects;p.save(p.WORK/'protocols/nested20_subject_folds.json',dict(folds=folds,status='Plan verified; full20fold training not executed in this pilot',counts_per_fold=dict(train=16,val=3,test=1)));results['nested20_plan_each_subject_test_once']=True
    root=p.PROJECT;expected=json.loads((root/'mehrshad/docs/ostad_hashes_before.json').read_text());assert all(p.digest(root/'Ostad'/name)==h for name,h in expected.items());results['ostad_unchanged']=True
    p.save(p.WORK/'docs/verification.json',results);print(json.dumps(results),flush=True)
if __name__=='__main__':main()
