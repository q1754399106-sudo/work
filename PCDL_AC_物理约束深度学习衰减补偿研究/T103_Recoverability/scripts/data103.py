"""Inputs and paired baselines. The four regression suites retain archived definitions."""
from pathlib import Path
import sys,os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
HOME=Path(__file__).resolve().parents[1]
PREV=HOME.parent/'T102_WeakCoherent'
sys.path.insert(0,str(PREV/'scripts'))
from model102 import BASE,inverse,restore101,torch,np,predict,SEEDS
from blind_data import Q,SEED,noise,injections,wav
from eval102 import heldout,load_case,viking,op,spectrum,norm,score_one,edge_masks,weak_areas,scores
import field,csv,json
RESULT=HOME/'results'
CACHE=HOME/'cache'
CACHE.mkdir(exist_ok=True)
def field_input():
    path=Path(os.getenv('VOLVE_SEGY',r'D:\ChatGPT\研究\地震衰减补偿研究\field_vsp_volve_f11_20261026\cache\seismic\MIG_RAW.segy'))
    field.OUT=RESULT
    y=field.fetch(path)
    meta=json.loads((RESULT/'field_meta.json').read_text())
    old=json.loads((BASE/'T10_1/field_meta.json').read_text())
    assert all(v==old[k] for k,v in meta.items() if k!='file')
    return y
def cases():
    for name in ['control','marmousi','viking_white','viking_ar']:
        d=viking(name.endswith('ar')) if name.startswith('viking') else load_case(name)
        yield name,0,d['observed'],d,None,Q
    ref=heldout(2)
    x=np.arange(128)
    u=(np.pi*35*(.002*np.arange(501)[:,None]-.865+.018*np.sin(x/29)-.009*(x>85)))**2
    for tag in ['ar','white']:
        y=noise(op()@ref,tag,8710203)
        for a in [0.,.65,1.4]:
            delta=a*(1-2*u)*np.exp(-u)*ref.std()
            yield f'held_{tag}_{a}',0,y+op()@delta,ref,delta,Q
    for i in range(12):
        ref,packet=injections(i)
        y=noise(op()@ref,'ar',SEED+700+i)
        for a in [0.,.5,.8,1.2]:
            delta=a*packet
            yield f'new_ar_{a}',i,y+op()@delta,ref,delta,Q
def volve():
    t=field_input()
    for val in (50,40,60):
        yield f'field_{val}',0,t,None,None,(val,val)
    for j in range(3):
        for kind,seed in [('native',845009),('white',845109)]:
            yield 'repeat_'+kind,j,noise(op()@t,kind,seed+j),t,None,Q
def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for row in rows for k in row))
        w.writeheader()
        w.writerows(rows)
def cache_path(name,i,s):return CACHE/f'{name}_{i}_{s}.npy'
def input_hash(y):
    import hashlib
    return hashlib.sha256(y.tobytes()).hexdigest()


