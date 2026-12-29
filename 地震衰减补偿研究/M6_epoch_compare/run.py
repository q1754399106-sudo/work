from pathlib import Path
import sys,os,json,ctypes,shutil,time
os.environ['OPENBLAS_NUM_THREADS']='1'
out=Path(__file__).resolve().parent
os.chdir(out.parent/'M6_PhysicsCoupled')
sys.path.insert(0,'scripts')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
src=Path('scripts/train.py').read_text().replace("Path('checkpoints',","Path('../M6_epoch_compare/checkpoints',").replace("Path('results',","Path('../M6_epoch_compare/results',")
src=src.replace('        rows.append(dict(epoch=',"""        if ep+1==epochs:t.save(model.state_dict(),ck.with_name(name.replace(stage+'_','last_')+'.pt'))
        rows.append(dict(epoch=""")
import train
exec(compile(src,'paired_train','exec'),train.__dict__)
import eval as ev
src=Path('scripts/eval.py').read_text().replace("'checkpoints/'","'../M6_epoch_compare/checkpoints/'").replace("Path('results',","Path('../M6_epoch_compare/results',")
exec(compile(src,'paired_eval','exec'),ev.__dict__)
assert train.dev=='cuda'
def history(p):return json.loads(p.read_text())['history']
def best(h):return min(h,key=lambda x:x['val'])['epoch']
tr=va=None
def process(p):
    global tr,va
    name=p.stem
    _,arch,arm,seed=name.split('_')
    h=history(p)
    ck=out/'checkpoints'/f'{name}.pt'
    if best(h)!=22:
        if tr is None:
            tr=train.batches('D:/M53_run27/train.npz',1200)
            va=train.batches('D:/M53_run27/val.npz',120)
        train.fit(arch,arm,int(seed),tr,va,'dev',22,16)
        last=name.replace('dev_','last_')
        ev.evaluate(last,Path('data'),'dev')
    else:
        if not ck.exists():shutil.copyfile(Path('checkpoints')/ck.name,ck)
    ev.evaluate(name,Path('data'),'dev')
    import subprocess
    subprocess.run([sys.executable,str(out/'summary.py')],check=True)
paths=[Path('results')/f'dev_{a}_{g}_{s}.json' for g in ['base','full'] for a in ['M4','M2'] for s in [67101,67102,67103]]
for p in sorted(paths,key=lambda p:0 if 'M4_base_67101' in p.name else 1 if 'base' in p.name else 2 if 'M2' in p.name else 3):
    while not p.exists():time.sleep(15)
    process(p)
print('DONE')
