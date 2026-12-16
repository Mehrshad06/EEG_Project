"""Numerical audit of user-provided accepted SSC manuscript; no model reproduction."""
from pathlib import Path
import json
import numpy as np
W=Path(__file__).resolve().parent;O=W/'docs';O.mkdir(exist_ok=True)
matrices={
 'Sleep-EDF-SC':[[7515,313,158,15,184],[222,1674,328,4,576],[46,249,16594,382,528],[19,2,510,5165,7],[68,517,532,3,6597]],
 'Sleep-EDF-X':[[62911,1280,722,54,984],[2118,11690,4308,525,2881],[3686,2515,58201,1634,3096],[17,65,948,11968,41],[668,3004,1484,197,20482]],
 'SHHS5463':[[413306,7325,18406,1688,4902],[9762,32939,9665,1261,8271],[9102,9043,611504,18931,16928],[1406,17,19002,201365,780],[4996,2857,19579,1143,213347]],
 'SC_N1_optimized':[[7443,455,109,68,210],[193,2179,173,7,252],[337,483,15308,642,1029],[68,10,671,4945,9],[404,541,610,109,6053]]}
result={}
for key,values in matrices.items():
 a=np.array(values);tp=a.diagonal();f1=2*tp/(a.sum(0)+a.sum(1));result[key]=dict(confusion=values,epochs=int(a.sum()),accuracy=float(tp.sum()/a.sum()),macro_f1=float(f1.mean()),per_stage_f1=f1.tolist())
result['HMC']=dict(macro_f1_from_rounded_table_f1=float(np.mean([83.4,55.2,82.5,87.6,75.0])/100),tableIX_macro_f1=.767)
result['abstract_vs_tableIX']={'Sleep-EDF-SC':dict(abstract_macro_f1=.845,table_macro_f1=.845,table_MGm=.901),'Sleep-EDF-X':dict(abstract_macro_f1=.896,table_macro_f1=.804,table_MGm=.896),'SHHS5463':dict(abstract_macro_f1=.895,table_macro_f1=.840,table_MGm=.895),'HMC':dict(abstract_macro_f1=.854,table_macro_f1=.767,table_MGm=.854)}
result['notes']=['Values manually transcribed and visually checked from provided author-accepted PDF,pp7–8 and10; they may differ from a corrected final version.','Abstract labels three MGm values as macroF1; do not use abstract as a validated benchmark.','SC TableII confusion totals42208 vs42308 in TablesI/IX;100 Wake epochs differ.','N1-focused TableVII improves N1 but reduces macroF1; text mentions61.0 baseline whereas TableII gives60.2.','These are source consistency checks,not replication or a claim of misconduct.']
(O/'paper_numerical_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print({k:round(v.get('macro_f1',v.get('tableIX_macro_f1',0))*100,2) for k,v in result.items() if isinstance(v,dict) and k!='abstract_vs_tableIX'})
