"""Regression tests for person separation, calibration and five-class metrics."""
import unittest
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score, average_precision_score
from subject_evaluation import metrics, calibrate, paired, aggregate, predict
from eesm_loso_engine import plan, inventory

def bundle(subject,seed):
    rng=np.random.default_rng(seed);y=np.tile(np.arange(5),8);z=rng.normal(size=(len(y),5));z[np.arange(len(y)),y]+=1
    return dict(truth=y,logits=z,subjects=np.repeat(subject,len(y)),records=np.repeat(subject+'_night',len(y)),epoch_ids=np.arange(len(y)))

class ProtocolTests(unittest.TestCase):
    def test_import_preserves_cuda_visibility(self):
        # A CPU-only helper must not silently change the training process's GPU selection.
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')
        result=subprocess.run([sys.executable,'-B','-c',
            "import os; import eesm_loso_engine; assert os.environ['CUDA_VISIBLE_DEVICES']=='0'; print('PASS')"],
            cwd=Path(__file__).resolve().parent,env=env,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout.strip(),'PASS')

    def test_metrics_and_fixed_threshold(self):
        d=bundle('subject',1);p=softmax(d['logits'],axis=1);r=metrics(d['truth'],d['logits'])
        self.assertAlmostEqual(r['Macro_F1'],f1_score(d['truth'],p.argmax(1),labels=range(5),average='macro'))
        self.assertAlmostEqual(r['N1_AP'],average_precision_score(d['truth']==1,p[:,1]))
        self.assertAlmostEqual(r['Brier'],np.square(p-np.eye(5)[d['truth']]).sum(1).mean())
        pred=predict(p,.9);self.assertTrue(np.all(pred[p[:,1]<.9]!=1))

    def test_overlap_rejected(self):
        with self.assertRaises(AssertionError):calibrate(bundle('same',1),bundle('same',2))

    def test_calibrator_does_not_fit_test_labels(self):
        val=bundle('validation',2);test=bundle('test',3)
        a,_=calibrate(val,test);changed=dict(test,truth=(test['truth']+1)%5);b,_=calibrate(val,changed)
        self.assertEqual(a,b);self.assertGreater(a['T'],0)
        self.assertEqual(a['fit_subjects'],['validation'])

    def test_bootstrap_paired_alignment(self):
        a=[dict(subject='a',N1_AP=.2),dict(subject='b',N1_AP=.4)]
        b=[dict(subject='b',N1_AP=.5),dict(subject='a',N1_AP=.3)]
        r=paired(a,b)['N1_AP'];self.assertAlmostEqual(r['mean_delta'],.1);self.assertEqual(r['n_improved'],2)
        self.assertEqual(aggregate(a),aggregate(a))

    def test_no_n1_support_has_explicit_flag(self):
        r=metrics(np.zeros(4,dtype=int),np.zeros((4,5)))
        self.assertEqual(r['N1_AP_defined'],0);self.assertTrue(all(np.isfinite(v) for v in r.values()))

    def test_loso_coverage_and_validation_balance(self):
        rows=inventory();folds=plan();seen=[]
        for f in folds:
            train=set(f['train_subjects']);val=set(f['val_subjects']);test=set(f['test_subjects'])
            self.assertEqual([len(train),len(val),len(test)],[7,2,1]);self.assertFalse(train&val or train&test or val&test)
            seen.extend(r['record'] for r in rows if r['subject'] in test)
            if 'sub-006' in val:
                other=next(iter(val-{'sub-006'}));self.assertEqual(sum(r['subject']==other for r in rows),2)
        self.assertEqual(len(seen),19);self.assertEqual(len(set(seen)),19)
        self.assertEqual(sum(r['epochs'] for r in rows),12226)
        self.assertTrue(all(sum(s in f['val_subjects'] for f in folds)==2 for s in {r['subject'] for r in rows}))

if __name__=='__main__':unittest.main()
