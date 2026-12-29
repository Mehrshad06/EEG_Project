"""Dynamic features available at epoch END. State is local to one contiguous run."""
from inputs import CACHE, OUT, save, read, np
from scipy.signal import welch
from scipy.ndimage import uniform_filter1d
from scipy.signal import sosfilt,butter

GROUPS={'attenuation':[0,1],'IAF':[2,3,4],'alpha_burst':[5,6],
        'slope90':[7],'entropy':[8],'sigma':[9,10]}

def bursts(x,band):
    z=sosfilt(butter(3,band,btype='bandpass',fs=100,output='sos'),x,axis=1)
    # 250 ms RMS; the window and threshold are entirely inside the current epoch.
    rms=np.sqrt(np.maximum(uniform_filter1d(z*z,size=25,axis=1),0))
    mask=rms>1.5*np.median(rms,axis=1,keepdims=True)
    mask[:,:50]=False
    row,on=np.where(np.diff(np.pad(mask.astype('int8'),((0,0),(1,1))),axis=1)==1)
    _,off=np.where(np.diff(np.pad(mask.astype('int8'),((0,0),(1,1))),axis=1)==-1)
    durations=(off-on)/100
    ok=durations>=.3
    row=row[ok]
    counts=np.bincount(row,minlength=len(x))
    total=np.bincount(row,weights=durations[ok],minlength=len(x))
    return np.c_[total/np.maximum(1,counts),total/30]

def compute(x,ids):
    assert len(ids)==len(x) and np.all(np.diff(ids)>0)
    f,ps=welch(x.reshape(-1,1000),fs=100,nperseg=400,noverlap=200)
    ps=ps.reshape(len(x),3,-1).astype(float)
    alpha=(f>=8)&(f<12)
    theta=(f>=4)&(f<8)
    a=np.log(ps[:,:,alpha].sum(2)+1e-10)
    ratio=np.log(ps[:,:,theta].sum(2)+1e-10)-a
    spectrum=ps.mean(axis=1)
    band=spectrum[:,(f>=.5)&(f<40)]
    band=band/np.maximum(1e-10,band.sum(axis=1,keepdims=True))
    out=np.zeros((len(x),11))
    out[:,8]=-(band*np.log(band+1e-15)).sum(1)/np.log(band.shape[1])
    out[:,5:7]=bursts(x,[8,12])
    out[:,9:11]=bursts(x,[12,16])
    out[:,0]=a[:,0]-a[:,-1]
    p=spectrum[:,alpha]
    peak=f[alpha][p.argmax(1)]
    strong=p.max(1)>2*np.median(p,axis=1)
    for i in range(len(ids)):
        if i==0 or ids[i]!=ids[i-1]+1:
            start=i
            iaf=10.
            seen=0
        if i>start:
            out[i,1]=a[i-1].mean()-a[i].mean()
        # Only earlier epochs calibrate the center used at i.
        out[i,2:5]=[iaf,np.log(spectrum[i,abs(f-iaf)<=1].sum()+1e-10),float(seen>0)]
        if i>=start+2:
            out[i,7]=ratio[i-2:i+1].ravel()@np.arange(-4,5)/10 # log ratio per minute
        if strong[i]:
            seen+=1
            iaf+=(peak[i]-iaf)/min(seen,10)
    assert np.isfinite(out).all()
    return out.astype('float32')

def prepare(record):
    f=CACHE/(record+'_dynamic.npz')
    if not f.exists():
        with np.load(CACHE/(record+'.npz')) as a:
            save(f,features=compute(a['x'],a['ids']))
    return np.load(f)['features']

def check():
    rng=np.random.default_rng(321)
    x=rng.normal(size=(12,3000)).astype('float32')
    x+=4*np.sin(2*np.pi*9*np.arange(3000)/100)
    ids=np.arange(12)
    ids[7:]+=2
    a=compute(x,ids)
    assert a[0,2]==10 and abs(a[1,2]-9)<.3 and a[7,2]==10
    np.testing.assert_allclose(a[7:],compute(x[7:],ids[7:]),atol=1e-6)
    x[5:]*=500
    np.testing.assert_allclose(a[:5],compute(x,ids)[:5],atol=1e-6)
    assert np.all(a[[0,1,7,8],7]==0)
    print('Future perturbation, gaps, 9-Hz IAF and warmup passed',flush=True)

if __name__=='__main__':
    check()
    for f in sorted(OUT.glob('*_inputs.json')):
        for r in read(f)['records']:
            prepare(r['record'])
        print(f.name,flush=True)
