from pathlib import Path
import json
import sleep_pipeline as p
import run_comprehensive as bench
if __name__=='__main__':
 full=p.WORK/'runs/comprehensive_20261115';rows=json.loads((full/'comparison.json').read_text());assert len(rows)==12
 winner=max(rows,key=lambda r:r['validation']['macro_f1'])['kind'];families=list(dict.fromkeys(['tiny_code','ours',winner]))
 root=p.WORK/'runs/comprehensive_robustness_20261115';root.mkdir(exist_ok=True)
 p.save_json(root/'plan.json',dict(families=families,seeds=[42,43,44],selection='Tiny and ours prespecified; additional best validation family if distinct',test_access=False))
 bench.split=p.make_split();train=[p.prepare(r) for r in bench.split['train']];val=[p.prepare(r) for r in bench.split['val']];bench.stats=p.training_stats(train);bench.train_ds=p.SleepSequences(train,bench.stats);bench.val_ds=p.SleepSequences(val,bench.stats)
 results=[r for r in rows if r['kind'] in families]
 for seed in [43,44]:
  bench.SEED=seed;bench.BASE=root/f'seed{seed}';bench.BASE.mkdir(exist_ok=True)
  for kind in families:
   for alpha in [False,True]:
    results.append(bench.train(kind,alpha));p.save_json(root/'comparison.json',results)
 p.save_json(root/'complete.json',dict(runs=len(results),families=families,seeds=[42,43,44],test_access=False))
 print('ROBUSTNESS RUNS COMPLETE; test not accessed',flush=True)
