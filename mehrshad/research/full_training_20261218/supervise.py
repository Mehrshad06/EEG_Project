"""Detached serial-GPU supervisor. Adopts active jobs; retries from checkpoints.
Never changes experimental hyperparameters after failure or uses test for tuning.
"""
from pathlib import Path
import os,sys,time,json,subprocess,ctypes,atexit,msvcrt
import psutil
ROOT=Path(r'C:\0Me\EEG_Project');WORK=ROOT/'mehrshad/research/full_training_20261218'
PY=Path(sys.executable)
PDFPY=Path(r'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1215-218-0_26.1215.218.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe')
RTLDEPS=Path(r'C:\Users\User\Documents\Codex\2026-11-11\c-me-eeg-project\work\pdf_rtl_deps')
def save(name,obj):
    f=WORK/name;t=f.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,default=str));os.replace(t,f)
def running(script):
    target=str(WORK/script).lower()
    for q in psutil.process_iter(['pid','cmdline']):
        try:
            if any(str(x).lower()==target for x in q.info.get('cmdline') or []):return q
        except psutil.Error:pass
    return None
def start(script,args,log):
    env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (WORK/log).open('a',encoding='utf-8') as out:
        proc=subprocess.Popen([str(PY),str(WORK/script),*args],cwd=WORK,stdout=out,stderr=subprocess.STDOUT,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
    print('Started',script,proc.pid,flush=True);return psutil.Process(proc.pid)
def main():
    lock=(WORK/'supervisor.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError('A supervisor already holds the project lock; do not start a duplicate')
    atexit.register(lock.close)
    # Only this supervisor's lifetime inhibits automatic system sleep, not display sleep.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001);atexit.register(lambda:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
    retries={};tasks=[('run_prepare_resilient.py',[],WORK/'eesm23_prepared.json','eesm23_preparation.log'),('run_nested20.py',['--batch','4'],WORK/'runs/nested20/complete.json','nested20.log'),('run_eesm23.py',['--batch','4'],WORK/'runs/eesm23/complete.json','eesm23_training.log')]
    last=0
    while True:
        status={};done=True
        for script,args,marker,log in tasks:
            if marker.exists():status[script]='complete';continue
            done=False
            if script=='run_eesm23.py' and not (tasks[0][2].exists() and tasks[1][2].exists()):status[script]='queued: GPU after nested20 and all20 paired nights ready';continue
            q=running(script)
            if q is None:
                count=retries.get(script,0)
                if count>=3:
                    save('BLOCKED.json',dict(task=script,reason='3 launches exited without completion marker; inspect log, no protocol changes made',log=str(WORK/log)));raise RuntimeError(f'{script} blocked after3 launches')
                q=start(script,args,log);retries[script]=count+1
            status[script]=dict(pid=q.pid,state='running',launches=retries.get(script,0))
        progress=dict(cv_completed_folds=len(list((WORK/'runs/nested20').glob('fold*/train_complete.json'))),cv_completed_arms=len(list((WORK/'runs/nested20').glob('fold*/*/complete.json'))),cv_total_folds=20,cv_total_arms=60,eesm_prepared_nights=len(list((ROOT/'mehrshad/data/eesm/processed/ds005178').glob('sub-*/ses-*/complete_v4.json'))),eesm_total_nights=20)
        save('STATUS.json',dict(tasks=status,progress=progress,updated_unix=time.time(),final_results=str(WORK/'reports/all_protocol_results.csv')))
        if time.time()-last>60:
            print(json.dumps(status),flush=True);subprocess.run([str(PY),str(WORK/'collect_results.py')],cwd=WORK,check=True);last=time.time()
        if done:
            subprocess.run([str(PY),str(WORK/'collect_results.py')],cwd=WORK,check=True)
            env=os.environ.copy();env['PYTHONPATH']=str(RTLDEPS)
            if PDFPY.exists():subprocess.run([str(PDFPY),str(WORK/'build_comparison_pdf.py')],cwd=WORK,env=env,check=True)
            save('ALL_COMPLETE.json',dict(finished_unix=time.time(),tasks=status));print('ALL TRAINING COMPLETE',flush=True);return
        time.sleep(5)
if __name__=='__main__':main()
