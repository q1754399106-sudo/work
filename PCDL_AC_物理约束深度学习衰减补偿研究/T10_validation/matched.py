"""Wait for completed training logs, then score matched refits and weak packets."""
from validation import *
from refit import FLAGS
from probe import probe
import time

def completed(k,s):
    log=OUT/f'{k}_{s}.csv'
    start=time.monotonic()
    while not (log.exists() and log.read_text().strip().split('\n')[-1].startswith('750,')):
        if time.monotonic()-start>900: raise TimeoutError(str(log))
        time.sleep(4)
    c=torch.load(OUT/f'{k}_{s}.pt',weights_only=True,map_location='cpu')
    assert c['seed']==s and c['variant']==k
    net=load10(s,'joint')
    net.load_state_dict(c['weights'])
    return net

def run():
    with (OUT/'fidelity.csv').open() as f:
        rows=[{k:v if k in ('section','model') else float(v) for k,v in r.items() if v!=''} for r in csv.DictReader(f)]
    with (ROOT/'probe.csv').open() as f:
        packet={(int(float(r['seed'])),int(float(r['trial']))):float(r['weak_db']) for r in csv.DictReader(f) if r['model']=='T10'}
    paired=[]
    colored=[]
    for k,flag in FLAGS.items():
        for s in SEEDS:
            net=completed(k,s)
            for name in ('control','marmousi'):
                d=load_case(name)
                reg=(*edge_masks(d),*weak_areas(d))
                z=invert(net,torch.Tensor(d['observed']),(float(d['q']),)*2,flag)[0].numpy()
                rows.append(score_one(name,d,s,k,z,reg))
                if k=='white':
                    # Paired AR noise on the central 80 traces, score the interior only.
                    a=d['attenuated'][:,200:280]
                    t=d['reference'][:,216:264]
                    for trial in range(2):
                        noise=lfilter([1],[1,-.75],np.random.default_rng(26000100+trial).normal(size=a.shape),axis=0)
                        y=torch.Tensor(a+noise*norm(a)/norm(noise)*10**(-15/20))
                        for label,model,mode in [('T10',load10(s,'mixed'),''),('white',net,flag)]:
                            v=invert(model,y,(50.,50.),mode)[0].numpy()[:,16:-16]
                            colored.append(dict(section=name,model=label,seed=s,trial=trial,
                                hf_db=20*np.log10(norm(spectrum(t))/norm(spectrum(v-t))),
                                deep_db=20*np.log10(norm(t[350:])/norm((v-t)[350:]))))
            print(k,s,'standard',flush=True)
            if k=='no_phys':
                for j in range(24):
                    y,t,q,mask=probe(j)
                    z=invert(net,y,(q,q))[0].numpy()
                    db=20*np.log10(norm(t[mask])/norm((t-z)[mask]))
                    full=packet[s,j]
                    paired.append(dict(seed=s,trial=j,T10=full,no_phys=db,delta=full-db))
        if k=='no_phys': write(OUT/'packet.csv',paired)
        export('standard',rows)
    export('colored',colored)

if __name__=='__main__':
    run()
