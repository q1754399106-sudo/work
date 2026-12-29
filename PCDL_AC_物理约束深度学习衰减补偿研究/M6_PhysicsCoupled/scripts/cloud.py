"""Run at project root. Python 3.12 / torch 2.6 CUDA."""
import subprocess,sys,os,json,hashlib
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('M6_ARCH','M2,M4')
root=Path(os.getenv('M6_DATA','data'))
root.mkdir(parents=True,exist_ok=True)
stage=sys.argv[1] if len(sys.argv)>1 else 'dev'
def call(script,*args):
    cmd=[sys.executable,'-u',script,*map(str,args)]
    print(*cmd,flush=True)
    with open('logs/cloud_'+stage+'.log','a',encoding='utf8') as f:
        print(*cmd,file=f,flush=True)
        subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
def run(s,*args):call('scripts/'+s+'.py',*args)
def ensure(tag,n):
    path=root/(tag+'.npz')
    if not path.exists():run('data',root,f'{tag}={n}')
    meta=json.loads((root/(tag+'_meta.json')).read_text(encoding='utf8'))
    assert len(meta)==n*(1 if tag in ('train','val') else 4)
def verify(tags):
    import numpy as np
    seen=set()
    for tag in tags:
        with np.load(root/(tag+'.npz')) as f:
            for x in f['D_sta']:
                h=hashlib.sha256((x/abs(x).max()).round(4).tobytes()).hexdigest()
                assert h not in seen,'duplicate section'
                seen.add(h)
    print('unique normalized waveforms',len(seen))
if __name__=='__main__':
    assert stage in ('pilot','dev','confirm')
    call('tests/check.py');call('tests/routes.py')
    ensure('train',1200);ensure('val',120)
    if stage=='confirm':
        gates=json.load(open('results/dev_gate.json'))
        if not gates['M4_full']:
            print('STOP: Transformer coupling did not pass development.');sys.exit(0)
        n=gates['per_regime']
        os.environ['M6_ARCH']='M2,M4'
    elif stage=='dev':n=60
    else:
        n=6;os.environ['M6_ARCH']='M2,M4,M5-G,M5-L'
    ensure(stage,n)
    verify(['train','val',stage]+(['dev'] if stage=='confirm' else []))
    run('train',stage,root,'base')
    if stage!='confirm':
        with open('results/'+('' if stage=='pilot' else stage+'_')+'aci.jsonl','w') as f:
            subprocess.run([sys.executable,'scripts/aci.py',str(root),stage],stdout=f,check=True)
    run('train',stage,root,'full')
    if stage=='pilot' or (stage=='dev' and os.getenv('M6_ALL')=='1'):
        run('train',stage,root,'k1,k3,k5,stop,wave,joint,w01,w10,film,noTS,noB')
    splits=[stage]
    if stage!='confirm':
        if not (root/'extra.npz').exists():run('data',root,'extra')
        splits.append('extra')
        if os.getenv('VOLVE'):splits.append('field')
    run('eval',root,stage,*splits)
    if stage=='pilot':run('budget',root,root)
    run('stats',stage)
    if stage!='confirm':
        run('mechanism',stage,root);run('transfer',stage)
    run('tables',stage);run('plots',stage,root)
    print(Path('results',stage+'_gate.json').read_text())
