"""Continue this bounded compute job through frozen evaluation and report generation."""
from pathlib import Path
import time,sys,subprocess,json
import sleep_pipeline as p
def main():
    markers=['runs/comprehensive_robustness_20261115/complete.json','runs/feature_research_20261116/complete.json','runs/fusion_research_20261116/complete.json'];last=None
    while True:
        state={name:(p.WORK/name).exists() for name in markers}
        if state!=last:print('Waiting for completed development stages:',state,flush=True);last=state
        if all(state.values()):break
        time.sleep(20)
    for script in ['extended_evaluation.py','make_benchmark_report.py','build_research_report.py']:
        print('Starting',script,flush=True);subprocess.run([sys.executable,str(p.WORK/script)],check=True)
    print('ALL FROZEN EVALUATIONS AND REPORTS COMPLETE',flush=True)
if __name__=='__main__':main()
