from core import *
from calibration import features
cal=json.load(open('cal.json'))
def estimate(y,s,r):
    X=features(y.cpu().numpy(),s,r.cpu().numpy())
    v=(X-cal['mean'])/cal['sd']@cal['coef']+cal['offset']
    return t.as_tensor(v,device=y.device,dtype=y.dtype).clamp(0,1)

def update(d,y,q,s,prefix=1,truth=None):
    parts=[];errors=[];half=[];phys=[]
    for i,(a,o,z) in enumerate(zip(w.flat(d).split(64),w.flat(y).split(64),w.flat(q).split(64))):
        H,N=w.kernel(z,.004,125,0,1024,0)
        if t.is_tensor(prefix):H=H*prefix[i*64:(i+1)*64]
        A=t.fft.irfft(H.conj().resolve_conj(),n=N)[...,:z.size(1)]
        errors.append((A@a[:,:,None]).squeeze(-1)-o)
        if truth is not None:
            phys.append((A@w.flat(truth)[i*64:i*64+64,:,None]).squeeze(-1))
        alpha=.5/(w.bound(A)+.1)
        v=a[:,:,None]
        for _ in range(3):
            v=v-alpha*(A.mT@(A@v-o[:,:,None])+.1*(v-a[:,:,None]))
        parts.append(v.squeeze(-1))
        v=a[:,:,None]
        for _ in range(3):
            v=v-.5*alpha*(A.mT@(A@v-o[:,:,None])+.1*(v-a[:,:,None]))
        half.append(v.squeeze(-1))
    return [w.restore(t.cat(k),d.shape) if k else None for k in (parts,errors,half,phys)]

def adaptive(pack,y,s,truth=None):
    d,q,u=pack
    fixed,e,h,P=update(d,y,q,s,constpre(s*.004/u.clamp_min(1e-9),s),truth)
    r=rms(e)/rms(y)
    n=((.54-r)/.22).clamp(0,1)
    one=t.ones_like(n)
    T=one*max(0,min(1,(s-32)/32))
    G=dict(raw=one*0,fixed=one,time=T,noiseOnly=n,adaptive=T*n)
    V={k:t.where(g[:,None,None]==1,fixed,d+g[:,None,None]*(fixed-d)) for k,g in G.items()}
    est=estimate(y,s,r)
    g=T*((.54-est)/.22).clamp(0,1) if s<=96 else G['adaptive']
    for k,v in [('cal',fixed),('half',h)]:
        G[k]=g;V[k]=t.where(g[:,None,None]==1,v,d+g[:,None,None]*(v-d))
    return V,G,r,est,e,P
@t.no_grad()
def main():
    check();ds=data();test(ds)
    meta=json.load(open('data/test_meta.json'))
    for seed in [61001,61002,61003]:
        if Path(f'results/{seed}.csv').exists() and len(Path(f'results/{seed}.csv').read_text().splitlines())==3361: continue
        ms=models(seed);rows=[]
        for i in range(0,240,2):
            s=meta[i]['start'];sl=slice(s,s+256)
            y,d,c,b,u=[v[i:i+2].cuda() for v in ds]
            scale=rms(y[:,sl])[:,None,None]
            y,d,c,b,u=y[:,sl]/scale,d[:,sl]/scale,c[:,sl]/scale,b[:,sl],u[:,s:s+1]
            a=predict(ms,y,s);z=predict(ms,c,s)
            for name in a:
                dp,q,ts=a[name]
                pred,G,r,est,e,P=adaptive(a[name],y,s,d);clean,J,rc,ec,_,_=adaptive(z[name],c,s)
                m=P-c;noise=y-c;rec=e+noise-m
                def dot(v,w):return (v*w).mean((1,2))/rms(y).square()
                true=rms(noise)/rms(y)
                diag=[true,est,ec,(r-true).abs(),(est-true).abs(),rms(m)/rms(y),rms(rec)/rms(y),dot(m,rec),dot(m,noise),dot(rec,noise)]
                assert t.allclose(r.square(),diag[5].square()+diag[6].square()+true.square()+2*(diag[7]-diag[8]-diag[9]),atol=1e-5)
                if i%48==0 and seed==61001:
                    assert t.allclose(pred['fixed'],arms(a[name],y,s)['equiv'],atol=1e-6)
                for k,v in pred.items():
                    vals=t.stack([20*(rms(d)/rms(v-d)).log10(),phase(v,d),rms(v-clean[k])/rms(y-c),rms(100/q-b),1000*rms(ts-u),rms(v-dp),20*(rms(d[:,128:])/rms((v-d)[:,128:])).log10(),G[k],J[k],r,rc,*diag],1)
                    assert t.isfinite(vals).all()
                    for j,line in enumerate(vals.tolist()):
                        rows.append([seed,i+j,s,meta[i]['regime'],name,k,*line])
                if i%48 in [0,36] and name=='E' and seed==61001:
                    np.savez(f'results/case{i}.npz',y=y[0].cpu(),truth=d[0].cpu(),q=q[0].cpu(),**{k:v[0].cpu() for k,v in pred.items()})
            if (i+2)%8==0:print(seed,i+2,time.ctime())
        with open(f'results/{seed}.csv','w',newline='') as f:
            wr=csv.writer(f);wr.writerow('seed,parent,start,regime,model,arm,snr,phase,noise,beta,prefix_ms,change,deep,gate,clean_gate,proxy,clean_proxy,actual_noise,est,clean_est,err0,err1,physics,reconstruction,mr,mn,rn'.split(','));wr.writerows(rows)
        check()
if __name__=='__main__':main()

