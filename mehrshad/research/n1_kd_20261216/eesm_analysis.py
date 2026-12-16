"""Inspect official EESM inventories; align one real paired ear/PSG night.
No sleep labels inferred from eye state. No model fitted or accuracy claimed here.
"""
from pathlib import Path
import json,re,hashlib,csv
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly,welch,butter,sosfiltfilt
from sklearn.metrics import f1_score,cohen_kappa_score,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]/'data/eesm'
OUT=ROOT/'analysis';OUT.mkdir(parents=True,exist_ok=True)
MAP={'Wake':0,'N1':1,'N2':2,'N3':3,'REM':4};NAMES=list(MAP)
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def catalog():
    rows=[];splits={};summary={}
    for ds in ['ds005185','ds005178']:
        tree=json.loads((ROOT/(ds+'_tree.json')).read_text());paths=[x['path'] for x in tree['tree'] if x['type']=='blob'];scores=[path for path in paths if 'task-sleep_acq-scoring' in path and path.endswith('_events.tsv')];sessions=sorted({'/'.join(path.split('/')[:2]) for path in scores});subjects=sorted({path.split('/')[0] for path in sessions})
        for ses in sessions:
            files=[path for path in paths if path.startswith(ses+'/eeg/') and 'task-sleep' in path]
            rows.append(dict(dataset=ds,subject=ses.split('/')[0],session=ses.split('/')[1],cohort_scoped_id=ds+'/'+ses.split('/')[0],scoring_files=';'.join(p for p in scores if p.startswith(ses+'/')),signal_files=';'.join(p for p in files if p.endswith('.set')),commit=tree['sha']))
        # The inspected pilot is explicitly development data, preserving future tests.
        other=[s for s in subjects if s!='sub-001'];order=np.random.default_rng(20261216).permutation(other);nt=int(.6*len(subjects));nv=int(.2*len(subjects));groups={'train':['sub-001']+order[:nt-1].tolist(),'val':order[nt-1:nt-1+nv].tolist(),'test':order[nt-1+nv:].tolist()};splits[ds]=groups
        assert not(set(groups['train'])&set(groups['test']) or set(groups['val'])&set(groups['test']))
        summary[ds]=dict(scored_nights=len(sessions),subjects=len(subjects),scoring_files=len(scores),commit=tree['sha'],official_url='https://openneuro.org/datasets/'+ds)
    with (OUT/'scored_sessions.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(OUT/'subject_split_proposed.json',dict(splits=splits,pilot_role='sub-001 development only; no model fitted yet',note='Keep datasets separate until cross-study participant identity is established; namespaces alone do not prove biological independence.'))
    save(OUT/'dataset_inventory.json',summary)
def interrater():
    folder=ROOT/'metadata/ds005185/sub-001/ses-001/eeg';files=sorted(folder.glob('*scoring*tsv'));a=pd.read_csv(files[0],sep='\t');b=pd.read_csv(files[1],sep='\t');merged=a.merge(b,on=['onset','duration']);x=merged['Scoring1'].to_numpy();y=merged['Scoring2'].to_numpy();valid=np.isin(x,[1,2,3,4,5])&np.isin(y,[1,2,3,4,5]);x,y=x[valid],y[valid]
    # Exported codes:1=W,2=REM,3=N1,4=N2,5=N3; other codes excluded.
    result=dict(dataset='EESM19',subject='sub-001',session='ses-001',valid_epochs=len(x),agreement=float((x==y).mean()),kappa=float(cohen_kappa_score(x,y)),per_stage_f1=f1_score(x,y,labels=[1,3,4,5,2],average=None,zero_division=0).tolist(),code_map={'1':'W','2':'REM','3':'N1','4':'N2','5':'N3'},scope='one prespecified night; not cohort agreement; Scoring1 vs Scoring2 is symmetric for F1')
    save(OUT/'pilot_interrater.json',result);fig,ax=plt.subplots(figsize=(7,4));bars=ax.bar(NAMES,np.array(result['per_stage_f1'])*100,color='#5c8dad');ax.bar_label(bars,fmt='%.1f',padding=3);ax.set_ylim(0,100);ax.set_ylabel('Inter-rater F1 (%)');ax.set_title('EESM19 / sub-001 / ses-001 — two expert scorings');fig.tight_layout();fig.savefig(OUT/'interrater_f1.png',dpi=160);plt.close(fig)

def pilot():
    ds='ds005178';rel=Path('sub-001/ses-001/eeg');meta=ROOT/'metadata'/ds/rel;raw=ROOT/ds/rel;prefix='sub-001_ses-001_task-sleep_acq-';e=loadmat(raw/(prefix+'earEEG_eeg.set'),simplify_cells=True);s=loadmat(raw/(prefix+'PSG_eeg.set'),simplify_cells=True);e=e.get('EEG',e);s=s.get('EEG',s)
    eraw=np.asarray(e['data']);sraw=np.asarray(s['data']);fs=float(e['srate']);assert fs==float(s['srate'])==250
    enames=[c['labels'] for c in e['chanlocs']];snames=[c['labels'] for c in s['chanlocs']]
    et=pd.read_csv(meta/(prefix+'earEEGtrigger_events.tsv'),sep='\t')['onset'].to_numpy(float);st=pd.read_csv(meta/(prefix+'PSGtrigger_events.tsv'),sep='\t')['onset'].to_numpy(float)
    assert len(et)==len(st)>=2 and np.all(np.diff(et)>0) and np.all(np.diff(st)>0)
    # Deliberately assert observed sample-index convention rather than treating as seconds.
    assert et.max()>float(e['pnts'])/fs and et.max()<float(e['pnts']);assert st.max()>float(s['pnts'])/fs and st.max()<float(s['pnts'])
    ear=eraw[enames.index('RT')].astype(float)-eraw[enames.index('LT')];scalp=sraw[snames.index('C4')].astype(float)-sraw[snames.index('M1')];eog=sraw[snames.index('EOGr')].astype(float)-sraw[snames.index('EOGl')]
    native=[ear,scalp,eog];signals=[];bad=[]
    for z in native:
        m=~np.isfinite(z);bad.append(m)
        if m.any():
            good=np.flatnonzero(~m);assert len(good)>1000;z=z.copy();z[m]=np.interp(np.flatnonzero(m),good,z[good])
        # Released PSG has large DC offsets; preserve original files and filter
        # continuous signals before anti-aliased resampling for the model cache.
        sos=butter(4,[.3,40],btype='bandpass',fs=fs,output='sos');signals.append(resample_poly(sosfiltfilt(sos,z),2,5))
    scoring=pd.read_csv(meta/(prefix+'scoring_events.tsv'),sep='\t');fail=pd.read_csv(meta/(prefix+'earEEGRecordingFailures_events.tsv'),sep='\t');accepted=[];labels=[];onsets=[];indices=[];reasons={}
    for index,row in scoring.iterrows():
        reason=None;start=float(row['onset']);duration=float(row['duration']);end=start+duration
        if row['scoring'] not in MAP:reason='unscored_or_artifact_label'
        elif abs(duration-30)>1e-5:reason='not_30seconds'
        elif start*fs<st[0] or end*fs>st[-1]:reason='outside_trigger_alignment_support'
        if reason is None:
            enative=np.interp(np.array([start,end])*fs,st,et);estart,eend=enative/fs
            if any((fail['onset']<eend)&((fail['onset']+fail['duration'])>estart)):reason='reported_recording_failure'
            elif any(bad[j][max(0,int((estart if j==0 else start)*fs)-1250):min(len(bad[j]),int((eend if j==0 else end)*fs)+1250)].any() for j in range(3)):reason='nonfinite_source_or_filter_halo'
        if reason:
            reasons[reason]=reasons.get(reason,0)+1;continue
        # All channels share the PSG scoring timeline; ear time is trigger-interpolated.
        times=start+np.arange(3000)/100;ear_positions=np.interp(times*fs,st,et)/fs*100;psg_positions=times*100
        if ear_positions[-1]>=len(signals[0]) or psg_positions[-1]>=min(len(signals[1]),len(signals[2])):
            reasons['outside_signal_bounds']=reasons.get('outside_signal_bounds',0)+1;continue
        block=np.stack([np.interp(ear_positions,np.arange(len(signals[0])),signals[0]),np.interp(psg_positions,np.arange(len(signals[1])),signals[1]),np.interp(psg_positions,np.arange(len(signals[2])),signals[2])]).astype('float32')
        accepted.append(block);labels.append(MAP[row['scoring']]);onsets.append(start);indices.append(index)
    x=np.stack(accepted);y=np.asarray(labels);indices=np.asarray(indices);assert np.isfinite(x).all()
    processed=ROOT/'processed/ds005178/sub-001/ses-001';processed.mkdir(parents=True,exist_ok=True)
    for name,value in [('x',x),('y',y),('psg_onsets_seconds',onsets),('scoring_row_indices',indices)]:np.save(processed/(name+'.npy'),value)
    info=dict(dataset='EESM23',subject='sub-001',session='ses-001',source_fs=250,target_fs=100,epoch_seconds=30,channels=['ear RT-LT','scalp C4-M1','EOG right-left'],units='uV',accepted_epochs=len(y),scoring_epochs=len(scoring),dropped=reasons,stage_counts={stage:int(sum(y==i)) for i,stage in enumerate(NAMES)},trigger_unit='sample indices in these exported TSVs, not seconds',alignment='ordered curated paired triggers, piecewise linear PSGsample->earsample; no extrapolation',trigger_psg_samples=st.tolist(),trigger_ear_samples=et.tolist(),trigger_offset_samples=(et-st).tolist(),filter='4th-order Butterworth0.3–40Hz zero-phase continuous filtering, then polyphase250->100Hz; offline preprocessing',quality='reject unknown/artifact scorings,reported recording failures,nonfinite source windows +5s halo; temporary interpolation only for filtering,not acceptance',scope='development pilot; no model training/validation/test accuracy; one subject cannot assess generalization',extra_ear_channel='ELE exists in .set but absent in channel TSV; excluded')
    save(OUT/'pilot_alignment_qc.json',info)
    f,psd=welch(x[:,0],fs=100,nperseg=400,noverlap=200,axis=-1);fig,axes=plt.subplots(1,2,figsize=(12,4))
    for c in range(5):
        if (y==c).any():axes[0].plot(f,10*np.log10(np.median(psd[y==c],axis=0)+1e-12),label=f'{NAMES[c]} (n={sum(y==c)})')
    axes[0].set(xlim=(.5,40),xlabel='Hz',ylabel='Median PSD (dB uV²/Hz)',title='Ear RT-LT, one night; descriptive');axes[0].legend(fontsize=8)
    pos=np.array([4,2,1,0,3]);line=np.full(len(scoring),np.nan);line[indices]=pos[y];axes[1].step(scoring['onset']/3600,line,where='post');axes[1].set_yticks(range(5),['N3','N2','N1','REM','W']);axes[1].set(xlabel='Hours from PSG recording start',title='Expert scoring; rejected windows shown as gaps');fig.tight_layout();fig.savefig(OUT/'ear_psd_hypnogram.png',dpi=160);plt.close(fig)
    # First N1 epoch is selected by an explicit rule, not by visual signal quality.
    chosen=int(np.flatnonzero(y==1)[0]);fig,axes=plt.subplots(3,1,figsize=(12,6),sharex=True)
    for i,ax in enumerate(axes):ax.plot(np.arange(3000)/100,x[chosen,i],linewidth=.7);ax.set_ylabel(info['channels'][i]+'\nuV')
    axes[0].set_title(f'Paired EESM23 N1 epoch at PSG {onsets[chosen]:.3f}s — same mapped time');axes[-1].set_xlabel('Seconds in 30-s expert-scored epoch');fig.tight_layout();fig.savefig(OUT/'paired_epoch.png',dpi=160);plt.close(fig)
    print(json.dumps(info),flush=True)
if __name__=='__main__':catalog();interrater();pilot()
