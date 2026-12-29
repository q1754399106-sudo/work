from net101 import *
import csv,time,os,json
from scipy.signal import resample_poly,lfilter
VAL=OUT.parent/'T10_validation'
sys.path.insert(0,str(VAL))
from validation import load_case,score_one as legacy_score,edge_masks,weak_areas,spectrum,norm,fidelity,geology,write,summarize
from probe import probe

def score_one(name,data,s,key,z,reg):
    # Legacy scorer shadows its model label on sections with an empty quiet mask.
    row=legacy_score(name,data,s,key,z,reg)
    row['model']=key
    return row

def read(path):
    with path.open() as f:
        return [{k:v if k in ('section','model','noise') else float(v) for k,v in row.items() if v!=''} for row in csv.DictReader(f)]

def save(name,rows):
    keys=dict.fromkeys(k for row in rows for k in row)
    write(OUT/(name+'.csv'),[{k:r.get(k,'') for k in keys} for r in rows])

def final_model(seed,variant):
    start=time.monotonic()
    log=OUT/f'{variant}_{seed}.csv'
    while not (log.exists() and log.read_text().strip().split('\n')[-1].startswith('450,')):
        if time.monotonic()-start>600:raise TimeoutError(log)
        time.sleep(4)
    return restore101(seed,variant)

def viking(ar):
    ref=geology('viking')
    clean=inverse(501,50.,50.)[0].numpy()@ref
    noise=lfilter([1],[1,-(.75 if ar else 0)],np.random.default_rng(210110).normal(size=ref.shape),axis=0)
    y=clean+noise*norm(clean)/norm(noise)*10**(-15/20)
    old=VAL/('viking_ar.npz' if ar else 'viking_white.npz')
    if old.exists():
        np.testing.assert_allclose(y,np.load(old)['observed'],atol=1e-9)
    return dict(reference=ref,observed=y,time_s=np.arange(501)*DT,distance_km=np.arange(241)*.0125)

def synthetic(s,variant):
    net=final_model(s,variant)
    rows=[]
    stats=[]
    key='T101' if variant=='full' else variant
    names=['control','marmousi']
    if variant=='full':names+=['viking_white','viking_ar']
    for name in names:
        data=viking(name=='viking_ar') if name.startswith('viking') else load_case(name)
        reg=(*edge_masks(data),*weak_areas(data))
        y=data['observed']
        z,d=predict(net,y)
        rows.append(score_one(name,data,s,key,z,reg))
        stats.append(dict(section=name,seed=s,model=key,**d))
        if variant=='full':
            np.save(OUT/f'{name}_{s}.npy',z)
            if name.startswith('viking'):
                global_out,_=predict(net,y,mode='global')
                rows.append(score_one(name,data,s,'global',global_out,reg))
                raw,_=predict(net,y,mode='no_guard')
                rows.append(score_one(name,data,s,'no_guard',raw,reg))
        print(key,name,s,d,flush=True)
    save(f'sections_{key}_{s}',rows)
    save(f'diag_{key}_{s}',stats)
    weak=[]
    for j in range(24):
        y,t,q,m=probe(j)
        z,_=predict(net,y.numpy(),(q,q))
        e=z-t
        weak.append(dict(model=key,seed=s,trial=j,weak_db=20*np.log10(norm(t[m])/norm(e[m])),
             deep_db=20*np.log10(norm(t[350:])/norm(e[350:])),hf_db=20*np.log10(norm(spectrum(t))/norm(spectrum(e)))))
    save(f'packet_{key}_{s}',weak)
    print(key,s,'packets done',flush=True)

def volve(s):
    net=final_model(s,'full')
    y=np.load(OUT/'local_input.npy')
    records=[]
    for q in [50.,40.,60.]:
        z,meta=predict(net,y,(q,q))
        if q==50:mid=z
        if s==91:np.save(OUT/f'local_Q{int(q)}.npy',z)
        a=inverse(501,q,q)[0].numpy()
        def adj(x):return np.sum(x[:,:-1]*x[:,1:])/(norm(x[:,:-1])*norm(x[:,1:]))
        records.append(dict(section=f'Q{int(q)}',model='T101',seed=s,rms_gain=norm(z)/norm(y),
          late_hf_gain=norm(spectrum(z))/norm(spectrum(y)),residual=norm(a@z-y)/norm(y),
          input_adjacent=adj(y),output_adjacent=adj(z),relative_to_Q50=norm(z-mid)/norm(mid),
          rho=meta['rho'],sigma_std=meta['sigma']))
        print('field',s,records[-1],flush=True)
    save(f'field_{s}',records)
    clean=inverse(501,50.,50.)[0].numpy()@y
    records=[]
    diags=[]
    for trial in range(3):
        n=np.random.default_rng(845009+trial).normal(size=(251,y.shape[1]))
        for k,noise in [('native',resample_poly(n,2,1,axis=0)[:501]),('white',np.random.default_rng(845109+trial).normal(size=y.shape))]:
            obs=clean+noise*norm(clean)/norm(noise)*10**(-15/20)
            z,d=predict(net,obs)
            e=z-y
            records.append(dict(section=k,model='T101',seed=s,trial=trial,all_db=20*np.log10(norm(y)/norm(e)),
                 deep_db=20*np.log10(norm(y[350:])/norm(e[350:])),hf_db=20*np.log10(norm(spectrum(y))/norm(spectrum(e))),
                 hf_ratio=norm(spectrum(z))/norm(spectrum(y)),**fidelity(y,z)))
            diags.append(dict(section=k,model='T101',seed=s,trial=trial,true_sigma=(obs-clean).std()/obs.std(),**d))
            print('repeat',k,s,trial,records[-1]['hf_db'],flush=True)
    save(f'repeat_{s}',records)
    save(f'noise_{s}',diags)

def prepare_field():
    import field
    field.OUT=OUT
    old=json.loads((VAL/'field_meta.json').read_text())
    y=field.fetch(Path(os.environ['VOLVE_DIR'])/old['file'])
    assert json.loads((OUT/'field_meta.json').read_text())==old
    if (VAL/'field_local.npz').exists():
        np.testing.assert_array_equal(y,np.load(VAL/'field_local.npz')['observed'])
    np.save(OUT/'local_input.npy',y)
    print('Volve SEG-Y verified',y.shape)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare_field()
    else:
        for task in sys.argv[2:]:
            s=int(sys.argv[1])
            if task=='paired':
                from paired101 import paired
                paired(s)
            elif task=='field':volve(s)
            else:synthetic(s,task)

