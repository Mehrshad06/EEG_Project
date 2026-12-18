"""Pinned metadata and checked S3 downloads, paired EESM23 preprocessing.
No model fitting, stage summaries or split decisions from held-out signals.
"""
from pathlib import Path
import json,time,hashlib,urllib.request,concurrent.futures,os,gc
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter,sosfiltfilt,resample_poly
ROOT=Path(r'C:\0Me\EEG_Project');DATA=ROOT/'mehrshad/data/eesm';WORK=ROOT/'mehrshad/research/full_training_20261218'
DS='ds005178';COMMIT='a57deb78cf1294497db88d73aaed06813850f236';MAPPING={'Wake':0,'N1':1,'N2':2,'N3':3,'REM':4}
class QualityExclusion(Exception):pass
def save(f,obj):
    f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(f.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));os.replace(tmp,f)
def fetch(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=60) as r:return r.read()
        except Exception:
            if attempt==3:raise
            time.sleep(2*(attempt+1))
def metadata(path):
    f=DATA/'metadata'/DS/path
    if not f.exists():f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(fetch(f'https://raw.githubusercontent.com/OpenNeuroDatasets/{DS}/{COMMIT}/{path}'))
    return path
def download(path):
    f=DATA/DS/path;mark=f.with_suffix('.download.json');url=f'https://s3.amazonaws.com/openneuro.org/{DS}/{path}'
    if mark.exists() and f.exists():
        m=json.loads(mark.read_text());assert f.stat().st_size==m['bytes'];return f
    with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60) as r:size=int(r.headers['Content-Length']);etag=r.headers['ETag'].strip('"')
    f.parent.mkdir(parents=True,exist_ok=True);part=f.with_suffix('.part')
    if f.exists():part=f
    else:
        for attempt in range(5):
            try:
                offset=part.stat().st_size if part.exists() else 0
                while offset<size:
                    end=min(size-1,offset+16*1024*1024-1)
                    req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{end}'})
                    with urllib.request.urlopen(req,timeout=60) as r:
                        if r.status!=206:raise RuntimeError('Server ignored bounded range')
                        assert r.headers['ETag'].strip('"')==etag
                        with part.open('ab' if offset else 'wb') as out:
                            while True:
                                block=r.read(1024*1024)
                                if not block:break
                                out.write(block)
                    now=part.stat().st_size
                    if now!=end+1:raise IOError('Incomplete bounded range')
                    offset=now
                if part.stat().st_size!=size:raise IOError('Incomplete download')
                break
            except Exception:
                if attempt==4:raise
                time.sleep(3)
    assert part.stat().st_size==size
    sha=hashlib.sha256();md5=hashlib.md5()
    with part.open('rb') as inp:
        while b:=inp.read(8*1024*1024):sha.update(b);md5.update(b)
    if '-' not in etag:assert md5.hexdigest()==etag,'S3 checksum mismatch'
    if part!=f:os.replace(part,f)
    save(mark,dict(url=url,bytes=size,sha256=sha.hexdigest(),etag=etag,metadata_commit=COMMIT));print('DOWNLOADED',path,size,flush=True);return f
def process(ses):
    dest=DATA/'processed'/DS/ses;marker=dest/'complete_v4.json'
    if marker.exists():assert json.loads(marker.read_text())['source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest();return
    subject,session=ses.split('/');prefix=f'{subject}_{session}_task-sleep_acq-';meta=DATA/'metadata'/DS/ses/'eeg'
    def table(acq,suffix='events.tsv'):return pd.read_csv(meta/(prefix+acq+'_'+suffix),sep='\t')
    et=table('earEEGtrigger')['onset'].to_numpy(float);st=table('PSGtrigger')['onset'].to_numpy(float)
    assert len(et)==len(st)==4,f'Unexpected trigger count {ses}'
    # Early preparation/video triggers can be duplicated or manually delayed.
    # Fixed rule for ALL sessions: use final two paired sleep-boundary anchors.
    all_et,all_st=et.copy(),st.copy();et,st=et[-2:],st[-2:]
    assert np.all(np.diff(et)>0) and np.all(np.diff(st)>0),f'Invalid sleep anchors {ses}'
    native=[];sample_counts=[];scalp_montage=None
    for acq,pairs in [('earEEG',[('RT','LT')]),('PSG',[('C4','M1'),('EOGr','EOGl')])]:
        path=download(f'{ses}/eeg/{prefix}{acq}_eeg.set');loaded=loadmat(path,simplify_cells=True);e=loaded.get('EEG',loaded);assert float(e['srate'])==250;names=[c['labels'] for c in e['chanlocs']];data=np.asarray(e['data']);sample_counts.append(data.shape[1])
        channel=table(acq,'channels.tsv');units={str(r['name']):str(r['units']) for _,r in channel.iterrows()}
        if acq=='PSG':
            scalp_montage=None
            for aa,bb in [('C4','M1'),('C3','M2')]:
                if aa not in names or bb not in names:continue
                z=data[names.index(aa)].astype('float64')-data[names.index(bb)].astype('float64');finite=np.isfinite(z)
                if finite.mean()>=.5 and np.std(z[finite])>1e-6:scalp_montage=aa+'-'+bb;pairs=[(aa,bb),('EOGr','EOGl')];break
            if scalp_montage is None:raise QualityExclusion(f'No viable C4-M1 or C3-M2 derivation: {ses}')
        for a,b in pairs:
            assert units[a].lower() in ['uv','µv','μv'] and units[b].lower() in ['uv','µv','μv'],(ses,a,units)
            native.append(data[names.index(a)].astype('float64')-data[names.index(b)].astype('float64'))
        del loaded,e,data;gc.collect()
    assert et.max()>sample_counts[0]/250 and et.max()<sample_counts[0] and st.max()>sample_counts[1]/250 and st.max()<sample_counts[1],f'Trigger units {ses}'
    assert np.max(np.abs((np.diff(et)/np.diff(st))-1))<.02,f'Clock mismatch {ses}'
    signals=[];bad_intervals=[]
    for z in native:
        bad=~np.isfinite(z);edges=np.diff(np.r_[False,bad,False].astype('int8'));bad_intervals.append(list(zip(np.flatnonzero(edges==1)-1250,np.flatnonzero(edges==-1)+1250)))
        if bad.any():
            good=np.flatnonzero(~bad)
            if len(good)<=1000:raise QualityExclusion(f'Channel has <=1000 finite source samples: {ses}')
            z[bad]=np.interp(np.flatnonzero(bad),good,z[good])
        signals.append(resample_poly(sosfiltfilt(butter(4,[.3,40],btype='bandpass',fs=250,output='sos'),z),2,5))
    del native;gc.collect()
    scoring=table('scoring');fail=table('earEEGRecordingFailures');accepted=[];labels=[];onsets=[];ids=[];drops={}
    for idx,row in scoring.iterrows():
        start=float(row['onset']);end=start+float(row['duration']);reason=None
        if row['scoring'] not in MAPPING:reason='unknown_or_artifact'
        elif abs(end-start-30)>1e-4:reason='non30s'
        elif start*250<st[0] or end*250>st[-1]:reason='outside_alignment_support'
        if reason is None:
            estart,eend=np.interp(np.array([start,end])*250,st,et)/250
            if any((fail['onset']<eend)&(fail['onset']+fail['duration']>estart)):reason='reported_failure'
            elif any(any(a<int((eend if j==0 else end)*250) and b>int((estart if j==0 else start)*250) for a,b in bad_intervals[j]) for j in range(3)):reason='nonfinite_or_5s_halo'
        if reason:drops[reason]=drops.get(reason,0)+1;continue
        times=start+np.arange(3000)/100;epos=np.interp(times*250,st,et)/2.5;pos=times*100
        if pos[0]<0 or epos[0]<0 or epos[-1]>=len(signals[0]) or pos[-1]>=min(len(signals[1]),len(signals[2])):drops['outside_signal']=drops.get('outside_signal',0)+1;continue
        # Local slices keep interpolation O(epoch length), not O(full-night length).
        def interp(z,p):
            lo=int(np.floor(p[0]));hi=int(np.ceil(p[-1]))+1;return np.interp(p,np.arange(lo,hi),z[lo:hi])
        block=np.stack([interp(signals[0],epos),interp(signals[1],pos),interp(signals[2],pos)]).astype('float32')
        if not np.isfinite(block).all() or block.std(-1).min()<1e-6:drops['degenerate']=drops.get('degenerate',0)+1;continue
        accepted.append(block);labels.append(MAPPING[row['scoring']]);onsets.append(start);ids.append(idx)
    if len(labels)<=50:raise QualityExclusion(f'At most50 valid epochs: {ses}; n={len(labels)}; drops={drops}')
    dest.mkdir(parents=True,exist_ok=True)
    for name,a in [('x',np.stack(accepted)),('y',labels),('ids',ids),('onsets',onsets)]:np.save(dest/(name+'.npy'),a)
    # QC summaries are not used for hyperparameter or epoch selection.
    save(marker,dict(subject=subject,session=session,epochs=len(labels),dropped=drops,channels=['ear RT-LT','scalp '+scalp_montage,'EOG right-left'],scalp_policy='first viable C4-M1 then C3-M2; >=50% paired finite samples and nonconstant; waveform-only QC, no labels/model scores',fs=100,filter='Butter4 0.3-40Hz zero-phase; polyphase250to100; offline',trigger_alignment='fixed last-two sleep anchors, linear drift correction; no extrapolation; early video/preparation triggers excluded',ear_triggers=et.tolist(),psg_triggers=st.tolist(),all_ear_triggers=all_et.tolist(),all_psg_triggers=all_st.tolist(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),commit=COMMIT));print('PREPARED',ses,len(labels),scalp_montage,drops,flush=True)
def main():
    tree=json.loads((DATA/(DS+'_tree.json')).read_text());assert tree['sha']==COMMIT
    paths=[x['path'] for x in tree['tree'] if x['type']=='blob'];sessions=sorted({'/'.join(x.split('/')[:2]) for x in paths if 'task-sleep_acq-scoring_events.tsv' in x});assert len(sessions)==20
    needed=[x for x in paths if any(x.startswith(s+'/eeg/') for s in sessions) and x.endswith('.tsv') and 'dataQual' not in x]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(metadata,needed))
    save(WORK/'protocols/eesm23_preparation.json',dict(sessions=sessions,commit=COMMIT,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),stage_map=MAPPING))
    exclusions={};usable=[]
    for ses in sessions:
        try:process(ses);usable.append(ses)
        except QualityExclusion as e:exclusions[ses]=str(e);print('QUALITY EXCLUSION',ses,str(e),flush=True)
    report=dict(sessions_examined=20,usable_sessions=usable,quality_exclusions=exclusions,completed=time.time(),rule='same waveform-only QC for all splits; known quality failures logged, software/assertion failures are NOT suppressed')
    save(WORK/'eesm23_prepared.json',report);save(WORK/'reports/eesm23_preparation_summary.json',report);print('EESM23 ALL20 PAIRED NIGHTS EXAMINED',len(usable),'usable',flush=True)
if __name__=='__main__':main()
