"""Extract only completed students' epoch embeddings on CPU. No outer test records."""
import os,sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode=True
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="2"
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter,sosfilt
import pyedflib

HERE=Path(__file__).resolve().parent
W=HERE.parent
OLD=W.parent/'n1_kd_20261216'
DATA=W.parents[1]/'data/eesm'
CACHE=HERE/'cache'
OUT=HERE/'results'
for d in [CACHE,OUT]: d.mkdir(exist_ok=True)
sys.path.insert(0,str(OLD))
from groupnorm_adapter import GroupNormModel

def read(f):
    return json.loads(f.read_text(encoding='utf8'))

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def save(f,**kw):
    tmp=f.with_suffix('.tmp.npz')
    np.savez(tmp,**kw)
    os.replace(tmp,f)

def ear(night):
    d=DATA/'processed/ds005178'/night
    qc=read(d/'complete_v4.json')
    t=np.load(d/'onsets.npy')
    ids=np.load(d/'ids.npy')
    y=np.load(d/'y.npy')
    f,=(DATA/'ds005178'/night/'eeg').glob('*earEEG_eeg.set')
    a=loadmat(f,simplify_cells=True)
    a=a.get('EEG',a)
    assert a['srate']==250
    names=[c['labels'] for c in a['chanlocs']]
    raw=a['data'][names.index('RT')].astype(float)-a['data'][names.index('LT')]
    # Fixed external time registration for annotation only. Causal filtering and
    # left-sample resampling. Never interpolate through NaNs using future samples.
    good=np.isfinite(raw)
    raw[~good]=0
    filtered=sosfilt(butter(6,[.3,38],fs=250,btype='bandpass',output='sos'),raw)
    x=np.empty((len(t),3000),np.float32)
    for i,start in enumerate(t):
        pos=np.floor(np.interp((start+np.arange(3000)/100)*250,
                        qc['psg_triggers'],qc['ear_triggers'])).astype(int)
        assert good[pos].all() and pos[-1] < np.interp((start+30)*250,qc['psg_triggers'],qc['ear_triggers'])
        x[i]=filtered[pos]
    assert np.allclose(np.diff(t),30*np.diff(ids),atol=.005)
    return x,y,ids

def scalp(r):
    d=OLD/'cache'/r['record']
    ids=np.load(d/'ids.npy')
    y=np.load(d/'y.npy')
    with pyedflib.EdfReader(r['path']) as edf:
        assert edf.getSignalLabels()[0]=='EEG Fpz-Cz' and edf.getSampleFrequency(0)==100
        x=edf.readSignal(0,start=int(ids[0])*3000,n=int(ids[-1]-ids[0]+1)*3000)
        x=x.reshape(-1,3000)[ids-ids[0]].astype('float32')
    np.testing.assert_allclose(x,np.load(d/'x.npy',mmap_mode='r')[:,0],atol=1e-4)
    return x,y,ids

def index(dataset):
    if dataset=='ear':
        split=read(OLD/'reports/subject_split_proposed.json')['splits']['ds005178']
        nights=read(W/'eesm23_prepared.json')['usable_sessions']
        return {key:[(s,n.replace('/','_'),n) for s in split[key] for n in nights if n.startswith(s+'/')] for key in split}
    split=read(OLD/'subject_split.json' if dataset=='pilot' else W/'runs/nested20'/dataset/'split.json')
    return {key:[(r['subject'],r['record'],r) for r in split[key]] for key in split}

def raw(dataset,record,item):
    f=CACHE/(record+'.npz')
    if not f.exists():
        x,y,ids=ear(item) if dataset=='ear' else scalp(item)
        assert np.isfinite(x).all() and x.shape==(len(y),3000) and np.all(np.diff(ids)>0)
        save(f,x=x,y=y,ids=ids)
    return f

@torch.inference_mode()
def extract(dataset):
    split=index(dataset)
    sets=[set(r[0] for r in split[k]) for k in ('train','val','test')]
    assert sum(map(len,sets))==len(set.union(*sets))
    assert list(map(len,sets))=={'ear':[6,2,2],'pilot':[12,4,4]}.get(dataset,[16,3,1])
    source='fold01' if dataset=='ear' else dataset
    model_dir=(OLD/'runs/edf20_gn_pilot' if source=='pilot' else W/'runs/nested20'/source)/'student_ce'
    assert (model_dir/'complete.json').exists()
    ck=torch.load(model_dir/'best.pt',map_location='cpu',weights_only=False)
    assert ck['epoch']==read(model_dir/'complete.json')['best']['epoch']
    m=GroupNormModel('student').eval().requires_grad_(False)
    m.load_state_dict(ck['model'])
    mu,sd=[ck['stats'][k][0] for k in ['mean','std']]
    if dataset=='ear':
        chunks=[np.load(raw(dataset,r,item))['x'] for _,r,item in split['train']]
        x=np.concatenate(chunks)
        mu,sd=float(x.mean(dtype=float)),float(x.std(dtype=float))
        del chunks,x
    manifest=dict(encoder=source,checkpoint_sha256=sha(model_dir/'best.pt'),epoch=ck['epoch'],
                  mean=mu,std=sd,train=sorted(sets[0]),validation=sorted(sets[1]),records=[])
    for key in ['train','val']:
        for subject,r,item in split[key]:
            f=raw(dataset,r,item)
            dest=CACHE/(dataset+'_'+r+'_emb.npz')
            x=np.load(f)['x']
            if not dest.exists():
                tensor=torch.from_numpy((x-mu)/sd)
                emb=torch.cat([m.net.encoder_eeg(z) for z in tensor.split(64)])
                torch.testing.assert_close(emb[:1],m.net.encoder_eeg(tensor[:1]),atol=3e-5,rtol=3e-5)
                assert torch.isfinite(emb).all()
                save(dest,h=emb.numpy(),checkpoint=manifest['checkpoint_sha256'])
            assert str(np.load(dest)['checkpoint'])==manifest['checkpoint_sha256']
            manifest['records'].append(dict(group=key,subject=subject,record=r,epochs=len(x)))
    (OUT/(dataset+'_inputs.json')).write_text(json.dumps(manifest,indent=2))
    print(dataset,len(manifest['records']),sum(r['epochs'] for r in manifest['records']),flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    for dataset in sys.argv[1:] or ['fold01','ear','fold02','fold03','pilot']:
        extract(dataset)
