"""Read-only audit of Ostad. Run from anywhere; all outputs stay in mehrshad.

Labels and 500 Hz are notebook assumptions, NOT independently verified metadata.
"""
from pathlib import Path
import contextlib, hashlib, io, json, platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.signal import welch, find_peaks, peak_prominences

BASE = Path(__file__).resolve().parents[2]
SOURCE = BASE / 'Ostad'
OUT = BASE / 'mehrshad' / 'results' / 'alpha_audit'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def spectrum(x, fs=500):
    return welch(x, fs=fs, window='hamming', nperseg=2*fs,
                 noverlap=fs, nfft=16384, detrend='constant', scaling='density')

def power(f, p, lo, hi):
    mask = (f >= lo) & (f <= hi)
    return float(np.trapezoid(p[mask], f[mask]))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = [SOURCE/'EOEC_EEG_Analysis.ipynb', SOURCE/'Raw EEG Data.txt']
    before = {p.name: sha(p) for p in inputs}
    nb = json.loads(inputs[0].read_text(encoding='utf-8'))
    # Execute only already-reviewed analysis cells. Never execute the saving cell.
    ns = {'__name__': '__audit__'}
    table_count = 0
    def display(table):
        nonlocal table_count
        table_count += 1
        table.to_json(OUT/f'teacher_table_{table_count}.json', orient='records', indent=2)
        print(table.to_string(index=False))
    ns['display'] = display
    figure_count = 0
    def show(*args, **kwargs):
        nonlocal figure_count
        for num in plt.get_fignums():
            figure_count += 1
            plt.figure(num).savefig(OUT/f'teacher_figure_{figure_count}.png', dpi=130)
        plt.close('all')
    original_show = plt.show
    plt.show = show
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            for i in [2,3,5,7,9,11,13,15]:
                exec(compile(''.join(nb['cells'][i]['source']), f'notebook-cell-{i}', 'exec'), ns)
                if i == 3:
                    ns['FILE_PATH'] = inputs[1]
    finally:
        plt.show = original_show
    (OUT/'teacher_execution.txt').write_text(log.getvalue(), encoding='utf-8')
    # Strict parsing preserves rows/column names; reject invalid samples explicitly.
    # Data lines have a trailing tab; whitespace parsing avoids pandas silently
    # treating the first measurement as an index and shifting channel names.
    names = inputs[1].open(encoding='utf-8-sig').readline().split()
    data = pd.DataFrame(np.loadtxt(inputs[1], skiprows=1), columns=names)
    assert list(data.columns) == ['EARR','T8','EMG','EARL','T7','CH33']
    assert np.isfinite(data.to_numpy(dtype=float)).all()
    fs = int(ns['FS'])
    intervals = ns['intervals']
    assert all(b-a+1 == 30*fs for a,b in intervals)
    assert all(intervals[i][1] < intervals[i+1][0] for i in range(3))
    rows, groups = [], []
    fig, axes = plt.subplots(2,2, figsize=(11,7), sharex=True)
    for ax, channel in zip(axes.flat, ['EARR','EARL','T8','T7']):
        psds = {'raw':[], 'cleaned':[]}
        for i,(start,end) in enumerate(intervals):
            x = data[channel].to_numpy()[start:end+1]
            _, mask, cleaned = ns['clean_segment'](x)
            for mode, values in [('raw',x),('cleaned',cleaned)]:
                f,p = spectrum(values)
                psds[mode].append(p)
                am = (f>=8)&(f<=12)
                rows.append(dict(channel=channel, trial=i+1, label_assumed=ns['SEGMENT_LABELS'][i],
                    start_sample=start, end_sample_inclusive=end, mode=mode,
                    replaced_samples=int(mask.sum()) if mode=='cleaned' else 0,
                    alpha_power=power(f,p,8,12), relative_alpha=power(f,p,8,12)/power(f,p,.5,45),
                    alpha_band_max_hz=float(f[am][np.argmax(p[am])])) )
        for mode in psds:
            ec=np.mean(np.asarray(psds[mode])[[0,2]],axis=0)
            eo=np.mean(np.asarray(psds[mode])[[1,3]],axis=0)
            ratio=power(f,ec,8,12)/power(f,eo,8,12)
            groups.append(dict(channel=channel,mode=mode,assumed_EC_over_EO_alpha=ratio,
                               difference_db=float(10*np.log10(ratio))))
            if mode=='cleaned':
                ax.plot(f,10*np.log10(np.maximum(ec,1e-30)),label='Trials 1+3 (assumed EC)')
                ax.plot(f,10*np.log10(np.maximum(eo,1e-30)),label='Trials 2+4 (assumed EO)')
                ax.set_title(f'{channel}: alpha ratio {ratio:.2f}')
        ax.axvspan(8,12,alpha=.13,color='gray'); ax.set_xlim(5,25)
        ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('PSD dB(file units²/Hz)')
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Exploratory alpha audit — condition labels unverified')
    fig.tight_layout(); fig.savefig(OUT/'alpha_channels.png',dpi=150); plt.close(fig)
    # Check direct reproduction independently on the notebook's actual EARL input.
    own=[x['alpha_power'] for x in rows if x['channel']=='EARL' and x['mode']=='cleaned']
    reference=[ns['bandpower_from_psd'](ns['freqs'],p,ns['alpha_band']) for p in ns['psd_by_segment']]
    np.testing.assert_allclose(own,reference,rtol=1e-10)
    # A known 10-Hz sinusoid validates peak location and integrated power (~A²/2).
    t=np.arange(15000)/fs
    f,p=spectrum(2*np.sin(2*np.pi*10*t))
    assert abs(f[np.argmax(p)]-10)<.05
    assert abs(power(f,p,8,12)-2)<.02
    trig=data['CH33'].to_numpy()
    peaks=np.asarray(ns['peak_indices'])
    result=dict(fs_assumed=fs,samples=len(data),duration_seconds=len(data)/fs,
        units='unknown file units',condition_labels='assumed from notebook, unverified by user',
        all_peaks=peaks.tolist(),selected_peaks=ns['selected_peaks'].tolist(),
        peak_heights=trig[peaks].tolist(),peak_prominences=peak_prominences(trig,peaks)[0].tolist(),
        peak_spacing_seconds=(np.diff(peaks)/fs).tolist(),intervals_inclusive=intervals,
        channels_summary=groups,trial_results=rows,source_sha256=before,
        checks={'finite_input':True,'nonoverlapping_trials':True,'teacher_reproduced':True,'synthetic_10Hz':True},
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))
    after={p.name:sha(p) for p in inputs}
    assert before==after, 'Ostad source changed during audit!'
    result['checks']['source_hashes_unchanged']=True
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['samples','all_peaks','peak_spacing_seconds','channels_summary','checks']},indent=2))

if __name__=='__main__':
    main()
