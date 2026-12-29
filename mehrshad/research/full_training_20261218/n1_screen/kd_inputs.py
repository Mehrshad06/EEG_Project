"""Fixed student_kd features. CPU only; distinct cache from the CE experiment."""
from inputs import W, OLD, CACHE, OUT, index, read, sha, save, np, torch, GroupNormModel, json

FOLDS=['fold01','fold02','fold03']
KD=CACHE/'kd'
REPORT=OUT/'kd'
for folder in [KD,REPORT]:
    folder.mkdir(exist_ok=True)

def load_student(name):
    source='fold01' if name=='ear' else name
    folder=W/'runs/nested20'/source/'student_kd'
    card=read(folder/'card.json')
    assert card['kd'] and card['role']=='student' and not card['test_access']
    ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    assert ck['epoch']==read(folder/'complete.json')['best']['epoch']
    model=GroupNormModel('student').eval().requires_grad_(False)
    model.load_state_dict(ck['model'])
    return model.net,ck['stats'],sha(folder/'best.pt')

@torch.inference_mode()
def extract(name):
    net,stats,digest=load_student(name)
    manifest=read(OUT/(name+'_inputs.json'))
    split=index(name)
    people=[set(v[0] for v in split[k]) for k in ['train','val','test']]
    assert len(set.union(*people))==sum(map(len,people))
    assert people[:2]==[set(manifest[k]) for k in ['train','validation']]
    assert [(g,s,r) for g in ['train','val'] for s,r,_ in split[g]]==[
        (row['group'],row['subject'],row['record']) for row in manifest['records']]
    mu,sd=manifest['mean'],manifest['std']
    if name!='ear':
        assert (mu,sd)==(stats['mean'][0],stats['std'][0])
    inputs={}
    for i,row in enumerate(manifest['records']):
        rec=row['record']
        raw=CACHE/(rec+'.npz')
        signature=sha(raw)
        dest=KD/(name+'_'+rec+'.npz')
        if dest.exists():
            with np.load(dest) as a:
                assert str(a['checkpoint'])==digest and str(a['source'])==signature
                assert float(a['mu'])==mu and float(a['sd'])==sd
        else:
            with np.load(raw) as a:
                z=torch.from_numpy((a['x']-mu)/sd)
                assert len(z)==row['epochs']
            h=torch.cat([net.encoder_eeg(v) for v in z.split(64)])
            assert h.shape==(len(z),256) and torch.isfinite(h).all()
            torch.testing.assert_close(h[:2],net.encoder_eeg(z[:2]),atol=3e-5,rtol=3e-5)
            save(dest,h=h.numpy(),source=signature,checkpoint=digest,mu=mu,sd=sd)
        inputs[rec]=signature
        if (i+1)%10==0: print(name,i+1,flush=True)
    meta=dict(dataset=name,checkpoint=digest,source=inputs,manifest=sha(OUT/(name+'_inputs.json')),
              encoder='fold01' if name=='ear' else name)
    (REPORT/(name+'_sources.json')).write_text(json.dumps(meta,indent=2))
    print('Ready',name,flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    for name in [*FOLDS,'ear']:
        extract(name)
