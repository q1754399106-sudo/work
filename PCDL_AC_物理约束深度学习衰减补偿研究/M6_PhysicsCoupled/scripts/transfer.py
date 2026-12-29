from eval import *
import physics_jointq as p,datasets_multisurvey as ds

def tasks():
    rng=np.random.default_rng(612098)
    for i in range(6):
        for dt,ref,nt in [(.004,125,320),(.002,250,512),(.004,90,256)]:
            r=ds.synthesize_section(ds.SURVEY_FAMILIES[i],'GasChimneyAnomaly','white',12,nt,128,dt,ref,rng)
            d,q=r['D_sta'],100/r['beta_true']
            if nt==320:
                yield i,'history',dt,ref,.256,r['D_obs'][64:],d[64:],q[64:]
                yield i,'short',dt,ref,0,r['D_obs'][:160],d[:160],q[:160]
                for f in [125,250]:
                    u,_=p.apply_gsls_2d(d,q,dt,f_ref_hz=f)
                    noise=r['D_obs']-r['D_clean_att']
                    y=u+noise*rms(u)/rms(r['D_clean_att'])
                    yield i,'gsls'+str(f),dt,125,0,y[:256].astype('float32'),d[:256],q[:256]
            else:yield i,'dt2' if nt==512 else 'ref90',dt,ref,0,r['D_obs'],d,q

@t.no_grad()
def run(stage):
    rows=[];samples=list(tasks())
    for arch in ['M2','M4']:
        for arm in ['base','full']:
            for seed in cfg[stage]:
                name=f'{stage}_{arch}_{arm}_{seed}'
                net=loadnet(name)
                for i,tag,dt,ref,off,y,d,q in samples:
                    scale=rms(y)
                    x=features(t.tensor(y[None]/scale,device=dev),dt)
                    for mode in ['relative','absolute']:
                        if mode=='absolute':x[:,-2]=(t.arange(len(y),device=dev)[:,None]*dt+off)/1.02
                        o=net(x,dt=dt,offset=off,ref=ref)
                        a=o['d_hat'][0].cpu().numpy()*scale
                        b=o['beta_hat'][0].cpu().numpy()
                        rows.append(dict(model=arch+'_'+arm,seed=seed,idx=i,regime=tag,mode=mode,snr=20*np.log10(rms(d)/rms(a-d)),beta=rms(b-100/q)))
                print(name,flush=True)
    save(Path('results',stage+'_transfer.csv'),rows)
if __name__=='__main__':run(sys.argv[1])
