"""Finish diagnostics once the local training and main evaluation have committed their logs."""
from pathlib import Path
import subprocess,sys,time,json
def wait(path,log):
    p=Path(path)
    while not p.exists():
        if 'Traceback' in Path(log).read_text(errors='replace'):
            raise RuntimeError('inspect '+log)
        time.sleep(30)
def run(name,*args,out=None):
    print(name,*args,flush=True)
    subprocess.run([sys.executable,'-u','scripts/'+name+'.py',*args],check=True,stdout=out)
wait('results/dev_M4_base_67103.json','logs/dev.log')
with open('results/dev_aci.jsonl','w') as f:run('aci','data','dev',out=f)
wait('results/dev_M4_full_67103.json','logs/dev.log')
wait('logs/dev_stats.log','logs/dev_eval.log')
wait('results/dev_gate.json','logs/dev_stats.log')
run('mechanism','dev','data')
run('transfer','dev')
run('profile_inference','dev')
run('tables','dev')
run('plots','dev','data')
print('Done',json.load(open('results/dev_gate.json')),flush=True)
