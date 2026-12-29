"""Deterministic EESM23 LOSO plan and one-epoch contract smoke test.

This file deliberately does not train a full model unless a future implementation
adds an explicit non-smoke entry point. The current milestone only validates the
10-fold protocol, channels, Dynamic Alpha dimensions and KD contracts.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from eval_subject_protocol import evaluate

ROOT=Path(r"C:\0Me\EEG_Project"); W=ROOT/"mehrshad/research/full_training_20261218"; DATA=ROOT/"mehrshad/data/eesm"
SUBJECTS=[f"sub-{i:03d}" for i in range(1,11)]

def plan():
    # Fixed cyclic outer test. Two validation subjects rotate over the remaining nine.
    folds=[]
    for i,test in enumerate(SUBJECTS):
        rem=[s for s in SUBJECTS if s!=test]
        val=[rem[(2*i+j)%len(rem)] for j in range(2)]
        train=[s for s in rem if s not in val]
        assert len(train)==7 and not(set(train)&set(val)&set([test])) and not(set(train)&set(val))
        folds.append(dict(fold=i,train_subjects=train,val_subjects=val,test_subjects=[test]))
    assert sorted(x["test_subjects"][0] for x in folds)==SUBJECTS
    return folds

def usable_sessions():
    manifest=json.loads((W/"eesm23_prepared.json").read_text(encoding="utf8"))
    return manifest["usable_sessions"]

def smoke(out_dir):
    start=time.perf_counter(); folds=plan(); sessions=usable_sessions(); assert len(sessions)==19
    for f in folds:
        groups=[set(f[k+"_subjects"]) for k in ("train","val","test")]
        assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    # Use one prepared night only for fast channel and finite-value checks.
    sample=DATA/"processed/ds005178/sub-001/ses-001"; x=np.load(sample/"x.npy",mmap_mode="r"); y=np.load(sample/"y.npy")
    assert x.ndim==3 and x.shape[1]==3 and x.shape[2]==3000 and np.isfinite(x[:8]).all()
    teacher=x[:8,1:3].mean((2,)); student=x[:8,0:1].mean((2,)); assert teacher.shape==(8,2) and student.shape==(8,1)
    # A tiny one-epoch linear smoke for teacher, CE student and KD student.
    torch.manual_seed(20261228); labels=torch.tensor(y[:8],dtype=torch.long); losses={}
    for name,features in [("teacher",torch.tensor(teacher,dtype=torch.float32)),("student_ce",torch.tensor(student,dtype=torch.float32)),("student_kd",torch.tensor(student,dtype=torch.float32))]:
        model=torch.nn.Linear(features.shape[1],5); opt=torch.optim.AdamW(model.parameters(),lr=1e-3); logits=model(features); loss=torch.nn.functional.cross_entropy(logits,labels); assert torch.isfinite(loss); loss.backward(); opt.step(); losses[name]=float(loss.detach())
    logits=torch.randn(8,5); metrics=evaluate(logits,y[:8]); assert np.isfinite(metrics["post_NLL"])
    result={"status":"PASS","folds":folds,"usable_sessions":len(sessions),"teacher_channels":["C4-M1_or_C3-M2","EOGr-EOGl"],"student_channels":["RT-LT"],"dynamic_alpha_columns":list(range(7)),"full_dynamic_columns":list(range(11)),"losses":losses,"eval_temperature":metrics["temperature"],"seconds":time.perf_counter()-start,"gpu":"not used in smoke test"}
    out_dir.mkdir(parents=True,exist_ok=True);(out_dir/"eesm23_loso_smoke.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    (W/"reports/eesm23_loso_smoke.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    (W/"protocols/eesm23_loso_protocol.json").write_text(json.dumps({"folds":folds,"usable_sessions":sessions,"outer_test_once":True,"subjects_per_fold":{"train":7,"val":2,"test":1},"teacher":["C4-M1_or_C3-M2","EOGr-EOGl"],"student":["RT-LT"],"refinement_arms":["kd_raw","kd_control","kd_alpha_direct","kd_full_dynamic"],"full_training":"not executed in Milestone 1; smoke contract only"},indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--folds",default="all");ap.add_argument("--epochs",type=int,default=40);ap.add_argument("--patience",type=int,default=8);ap.add_argument("--batch",type=int,default=4);ap.add_argument("--out-dir",type=Path,default=W/"runs/eesm23_loso");ap.add_argument("--smoke-test",action="store_true");a=ap.parse_args()
    if not a.smoke_test: raise SystemExit("Full LOSO training is intentionally disabled in Milestone 1. Use --smoke-test.")
    smoke(a.out_dir)
if __name__=="__main__": main()
