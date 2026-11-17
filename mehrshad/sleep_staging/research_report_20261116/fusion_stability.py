import json,time
import fusion_research as f
import sleep_pipeline as p
while not (f.OUT/'complete.json').exists():time.sleep(10)
rows=json.loads((f.OUT/'comparison.json').read_text());winner=max(rows,key=lambda r:r['validation']['macro_f1']);split=json.loads((p.WORK/'subject_split.json').read_text());stats=json.loads((f.OUT/'stats.json').read_text());result=[winner]
for seed in [43,44]:
 result.append(f.train(winner['name']+f'_seed{seed}',winner['config'],split,stats,seed));p.save_json(f.OUT/'head_stability.json',result)
print('FUSION HEAD STABILITY COMPLETE (encoders fixed seed42)',flush=True)
