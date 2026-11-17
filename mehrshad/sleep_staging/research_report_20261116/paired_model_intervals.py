"""Descriptive assessment of completed frozen predictions; no new selection."""
import json
import numpy as np
import sleep_pipeline as p
OUT=p.WORK/'runs/research_extension_20261116'
f=json.loads((OUT/'fusion_test.json').read_text());o=json.loads((p.WORK/'runs/comprehensive_20261115/retrospective_test/comparison.json').read_text());rng=np.random.default_rng(42);result={}
for name,baseline in [('boundary_gru20','ours_alpha'),('boundary_gru20','tiny_code_noalpha'),('embedding_gru20','ours_alpha')]:
 a=f[name];b=o[baseline];ids=sorted(a['per_subject']);delta=np.array([a['per_subject'][s]['macro_f1']-b['per_subject'][s]['macro_f1'] for s in ids]);boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(1)
 result[name+'_vs_'+baseline]=dict(pooled_delta=a['pooled']['macro_f1']-b['pooled']['macro_f1'],subject_mean_delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),note='Descriptive paired subject bootstrap, unadjusted, previously exposed holdout; no model selection from this analysis')
p.save_json(OUT/'selected_model_intervals.json',result)
