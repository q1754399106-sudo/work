"""Sequential GPU queue. Every fit gets an independent Python process."""
import csv,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]
WORK=Path(os.environ.get('PCDL_WORK',ROOT/'local'))
ROWS=list(csv.DictReader((ROOT/'runs.csv').read_text(encoding='utf-8-sig').splitlines()))
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inputs():
    return sorted(list((ROOT/'scripts').glob('*.py'))+[ROOT/n for n in ['PLAN_ZH.md','runs.csv','config.json','requirements.txt']])
def freeze():
    snap={p.relative_to(ROOT).as_posix():digest(p) for p in inputs()}
    snap['data_sha256']=digest(Path(os.environ['PCDL_AC_MARMOUSI2_MAT']))
    snap['python']=platform.python_version()
    snap['versions']=subprocess.check_output([sys.executable,'-c','import torch,scipy,numpy; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),scipy.__version__,numpy.__version__)'],text=True).strip()
    file=WORK/'freeze.json'
    if file.exists():
        if json.loads(file.read_text(encoding='utf8'))!=snap:raise RuntimeError('Frozen input or environment changed')
    else:file.write_text(json.dumps(snap,indent=2),encoding='utf8')
def result(r):
    return WORK/'fits'/r['run_id']/'result.json'
def read(r):
    j=json.loads(result(r).read_text(encoding='utf8'))
    assert j['row']==r and j['epochs_run']==180 and len(j['trace'])==180
    assert set(j['metrics'])=={'50','100','180','selected'}
    return j
def check(rows):
    pairs=defaultdict(list)
    reps=defaultdict(list)
    for r in rows:
        obj=read(r)
        pairs[r['pair_id']].append(obj)
        if r['batch']=='H0':reps[r['snr_db'],r['arm']].append(obj)
    for group in pairs.values():
        assert len(group)==3
        for k in ['input_hash','truth_hash','init_hash','n_params','device','torch_version']:
            assert len({j[k] for j in group})==1,k
    worst=0
    for a,b in reps.values():
        for key in ['input_hash','init_hash','best_epoch','sim_stop']:
            assert a[key]==b[key],key
        for ep in a['metrics']:
            for k in ['snr_fault','snr_blind']:
                diff=abs(a['metrics'][ep]['tile'][k]-b['metrics'][ep]['tile'][k])
                worst=max(worst,diff)
                assert diff<=.01,(a['row']['run_id'],ep,k,diff)
    return worst

def main():
    WORK.mkdir(parents=True,exist_ok=True)
    freeze()
    subprocess.run([sys.executable,'scripts/check_inputs.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-m','pytest','-q','scripts/test_h.py'],cwd=ROOT,check=True)
    assert len(ROWS)==420
    progress=WORK/'progress.json'
    def status(phase,r):
        n=sum(result(v).exists() for v in ROWS)
        tmp=progress.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(phase=phase,completed=n,current=r,time=time.time())),encoding='utf8')
        tmp.replace(progress)
    # Interleave H1 and H2 by seed after passing H0.
    order=sorted(range(len(ROWS)),key=lambda i:(0 if i<12 else 2 if i>=396 else 1,ROWS[i]['noise_seed'],i))
    for idx,i in enumerate(order):
        r=ROWS[i]
        if idx==12:
            print('H0 maximum SNR difference',check(ROWS[:12]),flush=True)
        if idx%3==0:
            for p in inputs():
                if digest(p)!=json.loads((WORK/'freeze.json').read_text(encoding='utf8'))[p.relative_to(ROOT).as_posix()]:
                    raise RuntimeError('Source changed')
        if not result(r).exists():
            status('training',r['run_id'])
            subprocess.run([sys.executable,'-u','scripts/run_h.py',str(i)],cwd=ROOT,check=True)
        read(r)
        if idx%3==2 and idx>=12:
            check([ROWS[j] for j in order[idx-2:idx+1]])
    freeze()
    check(ROWS)
    status('report','')
    subprocess.run([sys.executable,'scripts/report.py'],cwd=ROOT,check=True)
    status('ready','')
if __name__=='__main__':main()
