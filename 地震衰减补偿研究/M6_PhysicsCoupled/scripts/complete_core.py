from pathlib import Path
import os,subprocess as sp,sys,ctypes
os.environ.update(OPENBLAS_NUM_THREADS='1',M6_ARCH='M2,M4')
def run(task,log,*args):
    print(task,*args,flush=True)
    with open('logs/'+log+'.log','a',encoding='utf8') as f:
        sp.run([sys.executable,'-u','scripts/'+task+'.py',*args],stdout=f,stderr=sp.STDOUT,check=True)
if __name__=='__main__':
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    run('train','dev_resume','dev','D:/M53_run27','base,full')
    run('compare56','vs56_final')
    run('eval','dev_eval','data','dev','dev','extra','field','legacy')
    run('stats','dev_stats','dev')
    run('mechanism','dev_mechanism','dev','data')
    run('transfer','dev_transfer','dev')
    run('profile_inference','dev_latency','dev')
    run('tables','dev_tables','dev')
    run('plots','dev_plots','dev','data')
    print('COMPLETE',flush=True)
