"""Two independent seed workers, disjoint checkpoints; bounded CUDA allocators."""
import sys,json,time,subprocess,os
from pathlib import Path
import sleep_pipeline as p
ROOT=p.WORK/'runs/comprehensive_robustness_20261115';ROOT.mkdir(exist_ok=True)
def worker(seed):
    import torch
    import run_comprehensive as bench
    torch.cuda.set_per_process_memory_fraction(.38)
    rows=json.loads((p.WORK/'runs/comprehensive_20261115/comparison.json').read_text());winner=max(rows,key=lambda r:r['validation']['macro_f1'])['kind'];families=list(dict.fromkeys(['tiny_code','ours',winner]))
    bench.SEED=seed;bench.BASE=ROOT/f'seed{seed}';bench.BASE.mkdir(exist_ok=True);bench.split=p.make_split();p.seed_all();torch.set_num_threads(2)
    train=[p.prepare(r) for r in bench.split['train']];val=[p.prepare(r) for r in bench.split['val']];bench.stats=p.training_stats(train);bench.train_ds=p.SleepSequences(train,bench.stats);bench.val_ds=p.SleepSequences(val,bench.stats);result=[]
    for kind in families:
        for alpha in [False,True]:
            result.append(bench.train(kind,alpha));p.save_json(bench.BASE/'comparison.json',result)
    p.save_json(bench.BASE/'complete.json',dict(seed=seed,runs=len(result)))
def main():
    full=json.loads((p.WORK/'runs/comprehensive_20261115/comparison.json').read_text());winner=max(full,key=lambda r:r['validation']['macro_f1'])['kind'];families=list(dict.fromkeys(['tiny_code','ours',winner]))
    p.save_json(ROOT/'plan.json',dict(families=families,seeds=[42,43,44],selection='Tiny and ours prespecified; additional best validation family if distinct',test_access=False,execution='2 independent seed workers,2 CPU threads each; CUDA allocator cap38% each; identical batch/loss/epoch budgets'))
    workers=[];files=[]
    for seed in [43,44]:
        f=(ROOT/f'seed{seed}.log').open('a',encoding='utf-8');files.append(f);proc=subprocess.Popen([sys.executable,__file__,'--seed',str(seed)],stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));workers.append((seed,proc))
    last=None
    while True:
        status=[];results=[r for r in full if r['kind'] in families]
        for seed,proc in workers:
            folder=ROOT/f'seed{seed}';done=list(folder.glob('*/complete.json')) if folder.exists() else []
            for file in done:results.append(json.loads(file.read_text()))
            status.append((seed,len(done),proc.poll()))
            if proc.poll() not in [None,0]:raise RuntimeError(f'Seed {seed} failed; see seed log')
        p.save_json(ROOT/'comparison.json',results)
        if status!=last:print('Robustness workers',status,flush=True);last=status
        if all(proc.poll() is not None for _,proc in workers):break
        time.sleep(20)
    for f in files:f.close()
    expected=len(families)*2*3;assert len(results)==expected
    p.save_json(ROOT/'complete.json',dict(runs=len(results),families=families,seeds=[42,43,44],test_access=False));print('ROBUSTNESS COMPLETE',flush=True)
if __name__=='__main__':
    if '--seed' in sys.argv:worker(int(sys.argv[sys.argv.index('--seed')+1]))
    else:main()
