from m53_models import build_m53_model
import wang as w,torch as t,numpy as np,hashlib,json,time,csv
from pathlib import Path
from physics_jointq import compute_multiband_features_torch as feat
t.set_num_threads(2)
def check():
    for k,v in json.load(open('frozen.json')).items():
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==v,k
def models(seed):
    out={}
    for tag,key in zip(['B','F52','F75','F90'],['M54_QTime_G','M55_F','M56_F75','M56_F90']):
        c=t.load(f'weights/{key}_{seed}.pt',map_location='cpu',weights_only=True)
        assert c['seed']==seed and c['arch_name']==key
        m=build_m53_model(key);m.load_state_dict(c['state_dict'])
        out[tag]=m.eval().requires_grad_(False).cuda()
    return out
def predict(ms,y,s):
    x=feat(y)
    pair=['F52','F75'] if s else ['B','F90']
    with t.autocast('cuda'):
        out={k:ms[k](x,t_start_s=s*.004) for k in sorted(set(pair+['F52']))}
    def avg(keys):
        d,b,u=[t.stack([out[k][a].float() for k in keys]).mean(0) for a in ['d_hat','beta_hat','tstar_hat']]
        return d,100/b,u[:,:1,:]
    return dict(E=avg(pair),F52=avg(['F52']))
def pre(q,s):
    # Last sample of the separate prefix includes true Q at the window interface.
    if not s:return 1
    return t.cat([w.kernel(p,.004,125,0,1024,0)[0][:,-1:,:]*t.exp(-2j*t.pi*((s*t.arange(513,device=q.device))%1024)/1024) for p in w.flat(q[:,:s+1]).split(64)])
def solve(d,y,q,s,prefix=1):
    parts=[]
    for i,(a,o,z) in enumerate(zip(w.flat(d).split(64),w.flat(y).split(64),w.flat(q).split(64))):
        H,N=w.kernel(z,.004,125,0,1024,0)
        if t.is_tensor(prefix):H=H*prefix[i*64:(i+1)*64]
        A=t.fft.irfft(H.conj().resolve_conj(),n=N)[...,:z.size(1)]
        alpha=.5/(w.bound(A)+.1)
        v=a[:,:,None]
        for _ in range(3):
            v=v-alpha*(A.mT@(A@v-o[:,:,None])+.1*(v-a[:,:,None]))
        parts.append(v.squeeze(-1))
    return w.restore(t.cat(parts),d.shape)
def constpre(q,s):
    return w.kernel(w.flat(q),.004,125,s*.004,1024,0)[0] if s else 1
def arms(pack,y,s,hist=None,outside=None):
    d,q,u=pack
    c=t.full_like(q,60)
    res={'raw':d}
    for k,Q,P in [('constant',c,c[:,:1]),('first',q,q[:,:1]),('equiv',q,s*.004/u.clamp_min(1e-9))]:
        res[k]=solve(d,y,Q,s,constpre(P,s)) if s or k!='equiv' else res['first']
    if hist is not None:
        res['history']=solve(d,y,q,s,hist) if s else res['first']
        res['outside']=solve(d,y-outside,q,s,hist)
    return res
def rms(x):return x.square().mean((1,2)).sqrt()
def phase(a,b):
    A,B=[t.fft.rfft(v,dim=1) for v in (a,b)]
    return ((A*B.conj()).angle().abs()*B.abs().square()).sum((1,2))/B.abs().square().sum((1,2))*180/t.pi
def data():
    f=np.load('data/test.npz')
    return [t.from_numpy(f[k]).float() for k in ('D_obs','D_sta','D_clean_att','beta_true','tstar_true')]
def batch(ds,i,s,n=2):
    sl=slice(s,s+256)
    y,d,c,b,u=[v[i:i+n].cuda() for v in ds]
    a=rms(y[:,sl])[:,None,None]
    y,d,c=y/a,d/a,c/a
    q=100/b;h=pre(q,s)
    other=d.clone();other[:,sl]=0
    outside=w.forward_operator(other,q,nfft=1024,chunk=32)[:,sl]
    return y[:,sl],d[:,sl],c[:,sl],b[:,sl],u[:,s:s+1],h,outside
@t.no_grad()
def test(ds):
    for j,s in enumerate([0,32,64,96]):
        y,d,c,b,u,h,out=batch(ds,24*j,s,1)
        q=100/b
        A=t.cat([w.matrix(a,.004,125,0,1024,0) for a in w.flat(q).split(32)]) if not s else t.cat([t.fft.irfft((w.kernel(a,.004,125,0,1024,0)[0]*h[32*k:32*k+32]).conj().resolve_conj(),n=1024)[...,:256] for k,a in enumerate(w.flat(q).split(32))])
        recon=w.restore((A@w.flat(d)[:,:,None]).squeeze(-1),d.shape)+out
        e=float((recon-c).norm()/c.norm())
        v=solve(d,y,q,s,constpre(q[:,:1],s))
        g=w.solve(d,q,y,t.zeros(3,device='cuda'),t_offset=s*.004,nfft=1024)
        r=float((g-v).norm()/g.norm());print('test',s,e,r)
        assert max(e,r)<1e-4
@t.no_grad()
def main():
    check();ds=data();test(ds)
    meta=json.load(open('data/test_meta.json'))
    for seed in [61001,61002,61003]:
        if Path(f'results/{seed}.csv').exists() and len(Path(f'results/{seed}.csv').read_text().splitlines())==1153: continue
        ms=models(seed);rows=[]
        for i in range(0,96,2):
            s=meta[i]['start'];y,d,c,b,u,h,out=batch(ds,i,s)
            a=predict(ms,y,s);z=predict(ms,c,s)
            for name in a:
                dp,q,ts=a[name]
                pred=arms(a[name],y,s,h,out);clean=arms(z[name],c,s,h,out)
                for k,v in pred.items():
                    vals=t.stack([20*(rms(d)/rms(v-d)).log10(),phase(v,d),rms(v-clean[k])/rms(y-c),rms(100/q-b),1000*rms(ts-u),rms(v-dp),20*(rms(d[:,128:])/rms((v-d)[:,128:])).log10()],1)
                    assert t.isfinite(vals).all()
                    for j,line in enumerate(vals.tolist()):
                        rows.append([seed,i+j,s,meta[i]['regime'],name,k,*line])
                if i in [0,24,48,72] and name=='E' and seed==61001:
                    np.savez(f'results/case{s}.npz',y=y[0].cpu(),truth=d[0].cpu(),q=q[0].cpu(),**{k:v[0].cpu() for k,v in pred.items()})
            if (i+2)%8==0:print(seed,i+2,time.ctime())
        with open(f'results/{seed}.csv','w',newline='') as f:
            wr=csv.writer(f);wr.writerow('seed,parent,start,regime,model,arm,snr,phase,noise,beta,prefix_ms,change,deep'.split(','));wr.writerows(rows)
        check()
if __name__=='__main__':main()

