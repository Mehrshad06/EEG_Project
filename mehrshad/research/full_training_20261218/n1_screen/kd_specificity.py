"""Separate explicit alpha descriptors from theta/alpha slope and entropy/sigma.
CPU only. Keep the model, epochs, seeds and partitions of the KD screen fixed.
"""
from kd_compare import inputs, offline, SEEDS, FOLDS, KD, s, np, softmax, StandardScaler, save, sha
from features import GROUPS
from pathlib import Path
import json

PARTS = {
    'alpha': GROUPS['attenuation'] + GROUPS['IAF'] + GROUPS['alpha_burst'],
    'ratio': GROUPS['slope90'],
    'other': GROUPS['entropy'] + GROUPS['sigma'],
}
assert sorted(sum(PARTS.values(), [])) == list(range(11))
# B and D are read from the matched earlier experiment.
VARIANTS = {
    'A': ['alpha'],
    'R': ['ratio'],
    'O': ['other'],
    'RO': ['ratio', 'other'],
}
OUT = Path(__file__).resolve().parent/'results'/'specificity'

def train(fold):
    mode='epoch' if fold=='ear' else 'offline'
    net,h,dynamic,y,valid,tr,_,ids,sid,rec,train_mask,val=inputs(fold)
    prior=None
    if mode=='offline':
        h,prior=offline(net,h,valid)
    delta=np.diff(h,axis=0,prepend=h[:1])
    delta[~valid]=0
    raw=np.c_[h,delta,dynamic].astype('float32')
    x=StandardScaler().fit(raw[train_mask]).transform(raw).clip(-8,8)
    assert np.isfinite(x).all() and x.shape[1]==523
    frozen=KD/(fold+'_'+mode+'_scores.npz')
    with np.load(frozen) as original:
        for key,col in [('truth',y),('subject',sid),('record',rec),('ids',ids)]:
            np.testing.assert_array_equal(original[key],col[val])
        s.SEED=SEEDS[0]
        rep=softmax(s.fit_head(x,y,valid,tr,train_mask,False,prior)[:,:5],axis=1)
        np.testing.assert_allclose(rep,original['D_433'],atol=1e-6,rtol=1e-5)
    print('Matched full model probabilities',fold,flush=True)
    for seed in SEEDS:
        s.SEED=seed
        preds={}
        for label,groups in VARIANTS.items():
            cols=512+np.array(sum((PARTS[g] for g in groups), []))
            masked=x.copy()
            masked[:,512:]=0
            masked[:,cols]=x[:,cols]
            logits=s.fit_head(masked,y,valid,tr,train_mask,False,prior)
            preds[label]=softmax(logits[:,:5],axis=1)
        save(KD/f'specificity_{fold}_{seed}.npz',**preds,ref=sha(frozen))
        print(fold,seed,flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    (OUT/'design.json').write_text(json.dumps(dict(parts=PARTS,arms=VARIANTS,seeds=SEEDS,
        data='EDF fold01-03 offline; EESM23 fixed epoch encoder',outcomes=['N1 AP','macro-F1'],
        contrasts=['D-B','D-RO','A-B','R-B','O-B','RO-B','D+T-D'],
        rules=['argmax','N1>=0.50'],scope='exploratory validation only'),indent=2))
    for fold in ['ear',*FOLDS]:
        train(fold)
