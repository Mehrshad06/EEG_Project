"""Label-free offline night scaling; no statistics shared across recordings."""
from pathlib import Path
import numpy as np

MODE = 'robust_night_clip10'
IQR_NORMAL = 1.3489795


def transform(x, metadata):
    med = np.asarray(metadata['med'], dtype=np.float64)[None, :, None]
    scale = np.asarray(metadata['scale'], dtype=np.float64)[None, :, None]
    return np.clip((np.asarray(x, dtype=np.float64) - med) / scale, -10., 10.).astype('float32')


def describe(x):
    """Use all already retained waveform samples, never labels or another night."""
    assert x.ndim == 3 and x.shape[1:] == (3, 3000) and len(x)
    med, scale, clipped, post = [], [], [], []
    for channel in range(3):
        a = np.asarray(x[:, channel, :]).reshape(-1)
        assert np.isfinite(a).all()
        q25, middle, q75 = np.percentile(a, [25, 50, 75])
        sd = max(float((q75 - q25) / IQR_NORMAL), 1e-6)
        z = (a.astype(np.float64) - middle) / sd
        pct = float(100 * np.mean(np.abs(z) > 10))
        z = np.clip(z, -10., 10.)
        med.append(float(middle)); scale.append(sd); clipped.append(pct)
        post.append(dict(std=float(z.std()), p99=float(np.percentile(z, 99)),
                         max_abs=float(np.abs(z).max()), pct_clipped=pct))
    return dict(mode=MODE, med=med, scale=scale, pct_clipped=clipped, post=post,
                sample_count_per_channel=int(len(x) * 3000),
                fit_scope='own complete retained night; waveform only; offline')


def night_metadata(records):
    return {r['record']: describe(np.load(Path(r['folder']) / 'x.npy', mmap_mode='r'))
            for r in records}
