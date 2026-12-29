"""Leak-aware subject-level EEG metrics and calibration utilities.

Calibration is fit on validation logits and applied to a separate test array.
The module also supports a read-only audit of existing nested validation files.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, log_loss

CLASSES = ("W", "N1", "N2", "N3", "REM")

def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def _ece(prob, y, bins=15):
    conf = prob.max(1); pred = prob.argmax(1); out = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins, endpoint=False), np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): out += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(out)

def _metrics(y, prob, threshold=None):
    if threshold is None:
        p = prob.argmax(1)
    else:
        other = np.array([0, 2, 3, 4], dtype=int)
        p = np.where(prob[:, 1] >= threshold, 1, other[prob[:, other].argmax(1)])
    f = f1_score(y, p, labels=range(5), average=None, zero_division=0)
    c = np.zeros((5, 5), dtype=int)
    np.add.at(c, (y, p), 1)
    n1 = c[1].sum(); fp = c[:, 1].sum() - c[1, 1]
    return dict(N1_AP=float(average_precision_score(y == 1, prob[:,1])), Macro_F1=float(f.mean()), N1_F1=float(f[1]), N1_Precision=float(c[1,1]/max(1,c[:,1].sum())), N1_Recall=float(c[1,1]/max(1,n1)), N1_FP=int(fp), N1_as_W=int(c[1,0]), W_as_N1=int(c[0,1]), N1_as_N2=int(c[1,2]), N2_as_N1=int(c[2,1]), N1_as_REM=int(c[1,4]), REM_as_N1=int(c[4,1]))

def _temperature(val_logits, val_y):
    def objective(log_t):
        p = _softmax(val_logits / math.exp(float(log_t)))
        return log_loss(val_y, p, labels=range(5))
    r = minimize_scalar(objective, bounds=(-3, 3), method="bounded", options={"xatol": 1e-5})
    return float(math.exp(r.x))

def evaluate(val_logits, val_y, test_logits=None, test_y=None, subject=None, seed=20261228):
    val_logits = np.asarray(val_logits, float); val_y = np.asarray(val_y, int)
    test_logits = val_logits if test_logits is None else np.asarray(test_logits, float)
    test_y = val_y if test_y is None else np.asarray(test_y, int)
    raw = _softmax(test_logits); t = _temperature(val_logits, val_y); cal = _softmax(test_logits / t)
    return {"temperature_fit_scope": "validation_only", "temperature": t, "pre": _metrics(test_y, raw), "post": _metrics(test_y, cal), "pre_NLL": float(log_loss(test_y, raw, labels=range(5))), "post_NLL": float(log_loss(test_y, cal, labels=range(5))), "pre_Brier": float(np.mean((raw - np.eye(5)[test_y])**2)), "post_Brier": float(np.mean((cal - np.eye(5)[test_y])**2)), "pre_ECE": _ece(raw, test_y), "post_ECE": _ece(cal, test_y), "threshold_rule": "argmax and p(N1)>=0.5"}

def subject_summary(rows, seed=20261228, n_boot=10000):
    if not rows: return {}
    metrics = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k not in {"subject"}]
    out = {}
    rng = np.random.default_rng(seed)
    for k in metrics:
        a = np.asarray([r[k] for r in rows], float); idx = rng.integers(0, len(a), size=(n_boot, len(a)))
        out[k] = {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a)>1 else 0.0, "median": float(np.median(a)), "IQR": [float(np.quantile(a,.25)), float(np.quantile(a,.75))], "bootstrap95": [float(np.quantile(a[idx].mean(1),.025)), float(np.quantile(a[idx].mean(1),.975))]}
    return out

def audit_nested(root):
    root = Path(root); rows=[]
    for fold in sorted(root.glob("fold*"))[:3]:
        for arm in ("teacher", "student_ce", "student_kd"):
            f = fold/arm/"validation_predictions.npz"
            if not f.exists(): continue
            with np.load(f) as z:
                y=z["truth"].astype(int); p=z["prob"].astype(float); assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
                m=_metrics(y,p); m.update(fold=fold.name,arm=arm,n=int(len(y)),subjects=int(len(np.unique(z["subjects"]))))
                rows.append(m)
    if len(rows)!=9: raise RuntimeError(f"expected 9 validation arms, found {len(rows)}")
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--nested-root");ap.add_argument("--out",type=Path);ap.add_argument("--smoke",action="store_true");a=ap.parse_args()
    if a.smoke:
        rng=np.random.default_rng(7); z=rng.normal(size=(80,5)); y=rng.integers(0,5,80); result=evaluate(z,y); print(json.dumps(result,indent=2)); return
    if not a.nested_root: ap.error("--nested-root is required unless --smoke is used")
    rows=audit_nested(a.nested_root); out={"rows":rows,"summary":subject_summary(rows),"calibration_note":"Existing validation predictions are audited read-only. A deployable temperature requires a separate validation/test pair."}
    if a.out: a.out.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))
if __name__ == "__main__": main()
