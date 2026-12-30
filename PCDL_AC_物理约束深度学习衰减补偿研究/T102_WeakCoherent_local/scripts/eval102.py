from model102 import *
from blind_data import fault,injections,noise,SEED,Q
from engine import Suite
from assess101 import viking,load_case,edge_masks,weak_areas,score_one,norm,spectrum,probe,fidelity
from challenge import heldout
from scipy.signal import resample_poly
import csv,json,time,hashlib
import field
def field_data():
    field.OUT=R
    path=Path(os.getenv('VOLVE_SEGY',r'D:\ChatGPT\研究\地震衰减补偿研究\field_vsp_volve_f11_20261026\cache\seismic\MIG_RAW.segy'))
    obs=field.fetch(path)
    meta=json.loads((R/'field_meta.json').read_text())
    old=json.loads((BASE/'T10_1/field_meta.json').read_text())
    assert all(v==old[k] for k,v in meta.items() if k!='file')
    return obs

def op(q=Q):return inverse(501,*q)[0].numpy()
def db(t,z):return 20*np.log10(norm(t)/norm(t-z))
def scores(t,z):
    u,v=spectrum(t),spectrum(z)
    return dict(all_db=db(t,z),deep_db=db(t[350:],z[350:]),hf_db=db(u,v),hf_ratio=norm(v)/norm(u),
                deep_norm=norm(z[350:])/norm(t[350:]),**fidelity(t,z))

def test(s,field_y):
    suite=Suite(s)
    start=time.time()
    rows=[]
    def log(section,case,model,**scores):
        assert np.isfinite(list(scores.values())).all()
        rows.append(dict(section=section,case=case,seed=s,model=model,**scores))
    def flush():
        path=R/f'eval_{s}.csv'
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader()
            w.writerows(rows)
        print(s,rows[-1]['section'],len(rows),round(time.time()-start,1),flush=True)
    for name in ['control','marmousi','viking_white','viking_ar']:
        d=viking(name.endswith('ar')) if name.startswith('viking') else load_case(name)
        reg=(*edge_masks(d),*weak_areas(d))
        y=d['observed']
        for m,z in suite(y).items():
            r=score_one(name,d,s,m,z,reg)
            r.pop('seed');r.pop('section');r.pop('model')
            log(name,0,m,**r)
            if m=='T101':
                print(name,'max abs to CPU',np.abs(np.load(BASE/'T10_1'/f'{name}_{s}.npy')-z).max(),flush=True)
            if s==91 and m in ['T101','full']:np.save(R/f'{name}_{m}.npy',z)
        flush()
    def inject(ref,packet,i,kind,seed,amps,tag):
        y=noise(op()@ref,kind,seed)
        base=suite(y)
        for a in amps:
            t=packet*a
            sig=spectrum(t)
            for m,z in suite(y+op()@t).items():
                diff=spectrum(z-base[m])
                log(f'{tag}_{kind}_{a}',i,m,response=np.vdot(sig,diff).real/norm(sig)**2,
                    response_error=norm(diff-sig)/norm(sig),null_ratio=norm(spectrum(base[m]))/norm(spectrum(ref)),
                    null_error=norm(spectrum(base[m]-ref))/norm(spectrum(ref)),**scores(ref+t,z))
    ref=heldout(2)
    x=np.arange(128)
    u=(np.pi*35*(DT*np.arange(501)[:,None]-.865+.018*np.sin(x/29)-.009*(x>85)))**2
    for kind in ['ar','white']:
        inject(ref,(1-2*u)*np.exp(-u)*ref.std(),0,kind,8710203,[.65,1.4],'held')
    flush()
    for i in range(12):
        inject(*injections(i),i,'ar',SEED+700+i,[.5,.8,1.2],'new')
        if i%3==2:flush()
    for i in range(6):
        t=fault(i)
        for j,kind in enumerate(['white','ar','native']):
            y=noise(op()@t,kind,SEED+80+3*i+j)
            for m,z in suite(y).items():log('fault_'+kind,i,m,**scores(t,z))
        if i<2:
            for tQ,options in [(Q,[35,40,50,60,65]),((70.,35.),[None,50])]:
                y=noise(op(tQ)@t,'ar',SEED+80+3*i+1)
                for val in options:
                    q=(val,val) if val else tQ
                    for m,z in suite(y,q).items():
                        log(f'Q{int(tQ[0])}_{val or "true"}',i,m,**scores(t,z))
        flush()
    for i in range(24):
        obs,t,q,mask=probe(i)
        for m,z in suite(obs.numpy(),(q,q)).items():log('packets',i,m,weak_db=db(t[mask],z[mask]),**scores(t,z))
    flush()
    if field_y is None:return
    y=field_y
    for val in [50,40,60]:
        q=(val,val)
        result=suite(y,q)
        if val==50:mid=result
        for m,z in result.items():
            log('field_'+str(val),0,m,rms_gain=norm(z)/norm(y),late_hf_gain=norm(spectrum(z))/norm(spectrum(y)),
                residual=norm(op(q)@z-y)/norm(y),relative_to_Q50=norm(z-mid[m])/norm(mid[m]))
    for trial in range(3):
        for kind,seed in [('native',845009),('white',845109)]:
            obs=noise(op()@y,kind,trial+seed)
            for m,z in suite(obs).items():log('repeat_'+kind,trial,m,**scores(y,z))
    flush()
if __name__=='__main__':
    y=None if '--synthetic' in sys.argv else field_data()
    for seed in SEEDS:
        if str(seed) in sys.argv or not set(map(str,SEEDS)).intersection(sys.argv):test(seed,y)

