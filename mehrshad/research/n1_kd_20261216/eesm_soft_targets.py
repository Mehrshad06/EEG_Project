"""Development-only dual-rater target construction; no new model score."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]/'data/eesm'
split=json.loads((ROOT/'analysis/subject_split_proposed.json').read_text())['splits']['ds005185'];assert 'sub-001' in split['train']
folder=ROOT/'metadata/ds005185/sub-001/ses-001/eeg';a,b=[pd.read_csv(path,sep='\t') for path in sorted(folder.glob('*scoring*tsv'))];merged=a.merge(b,on=['onset','duration']);valid=merged['Scoring1'].isin([1,2,3,4,5])&merged['Scoring2'].isin([1,2,3,4,5]);data=merged.loc[valid]
code={1:0,3:1,4:2,5:3,2:4};y1=np.array([code[int(i)] for i in data['Scoring1']]);y2=np.array([code[int(i)] for i in data['Scoring2']]);prob=.5*(np.eye(5)[y1]+np.eye(5)[y2]);assert np.allclose(prob.sum(1),1)
out=ROOT/'processed/ds005185/sub-001/ses-001';out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out/'dual_rater_targets.npz',onsets=data['onset'].to_numpy(),duration=data['duration'].to_numpy(),prob=prob.astype('float32'),rater1=y1,rater2=y2,agreement=y1==y2,original_rows=np.flatnonzero(valid))
(out/'target_policy.json').write_text(json.dumps(dict(policy='Equal average of two independent expert one-hot labels; omit epochs invalid for either rater; no hard relabeling of disagreements',stage_order=['W','N1','N2','N3','REM'],development_only=True,epochs=len(data),disagreement_epochs=int(sum(y1!=y2)),training_status='Target builder tested on real metadata; no model trained using these targets yet'),indent=2),encoding='utf-8')
print('Development dual-rater targets ready:',len(data),'epochs;',sum(y1!=y2),'disagreements',flush=True)
