from core import *
import torch.nn.functional as F
def options(q,idx):
    const=t.full_like(q,60.)
    mean=t.ones_like(q)/q.reciprocal().mean((1,2),keepdim=True)
    smooth=1/F.avg_pool2d(q.reciprocal()[:,None],(33,9),1,(16,4),count_include_pad=False)[:,0]
    gen=t.Generator(device=q.device).manual_seed(640000+idx)
    jitter=q*(.8+.4*t.rand(q.shape,generator=gen,device=q.device))
    return dict(q60=const,mean=mean,swap=q.flip(0),smooth=smooth,jitter=jitter,low=.8*q,high=1.2*q,pred=q)
def evaluate(pack,y,s,idx,truth=None):
    d,q,u=pack
    P=constpre(s*.004/u.clamp_min(1e-9),s)
    opts=options(q,idx)
    if truth is not None:
        qt,H,out,clean,ref=truth
        opts.update(trueQ=qt,hist=q,both=qt)
    else:opts.pop('swap')
    opts['constant']=opts['q60']
    V={'raw':d};stats={'raw':[rms(d)*0]*4}
    for key,z in opts.items():
        prefix=H if key in ['hist','both'] else (constpre(z[:,:1],s) if key=='constant' else P)
        obs={key:y}
        if truth is not None and key in ['pred','trueQ','hist','both']:
            obs[dict(pred='edge',trueQ='qe',hist='he',both='full')[key]]=y-out
            if key=='both':obs['noNoise']=clean-out
        B=t.stack([w.flat(v) for v in obs.values()],-1)
        D=w.flat(d)[:,:,None];L=[];bounds=[];errs=[];miss=[]
        for j,a in enumerate(w.flat(z).split(64)):
            sl=slice(j*64,j*64+64)
            K,N=w.kernel(a,.004,125,0,1024,0)
            if t.is_tensor(prefix):K=K*prefix[sl]
            A=t.fft.irfft(K.conj().resolve_conj(),n=N)[...,:a.size(1)]
            b=w.bound(A);bounds.append(b.flatten())
            v=v0=D[sl];o=B[sl]
            errs.append(A@v0-o)
            if truth is not None:
                miss.append(A@w.flat(ref)[sl,:,None]-w.flat(clean)[sl,:,None])
            for _ in range(3):
                v=v-.15*(A.mT@(A@v-o)+.1*(v-v0))
            L.append(v)
        bd=t.cat(bounds).reshape(len(y),-1).amax(1)
        for k,r in enumerate(obs):
            V[r]=w.restore(t.cat(L)[:,:,k],y.shape)
            if truth is not None:
                m=w.restore(t.cat(miss)[:,:,0],y.shape)+(out if r!=key else 0)
                stats[r]=[rms(100/z-100/qt),rms(m),rms(w.restore(t.cat(errs)[:,:,k],y.shape)),bd]
    return V,stats
@t.no_grad()
def main():
    check();ds=data()
    meta=json.load(open('data/test_meta.json'))
    for seed in [61001,61002,61003]:
        ms=models(seed);rows=[]
        for i in range(0,144,2):
            s=meta[i]['start'];y,d,c,b,u,h,out=batch(ds,i,s)
            p=predict(ms,y,s)['E'];z=predict(ms,c,s)['E'];q=100/b
            V,S=evaluate(p,y,s,i,(q,h,out,c,d))
            C,_=evaluate(z,c,s,i,(q,h,out,c,d))
            if i%48==0:
                assert S['full'][1].max()<1e-4
                print('check',seed,i,S['full'][1].tolist(),len(V))
            for k,v in V.items():
                vals=t.stack([20*(rms(d)/rms(v-d)).log10(),phase(v,d),rms(v-C[k])/rms(y-c),rms(v-p[0]),20*(rms(d[:,128:])/rms((v-d)[:,128:])).log10(),20*(rms(d)/rms(C[k]-d)).log10(),*S[k]],1)
                assert t.isfinite(vals).all()
                for j,line in enumerate(vals.tolist()):
                    rows.append([seed,i+j,4*s,meta[i+j]['regime'],k,*line])
            if seed==61001 and i%48 in [0,36]:
                np.savez(f'results/case{i}.npz',obs=y[0].cpu(),truth=d[0].cpu(),Q=q[0].cpu(),estimate=p[1][0].cpu(),**{k:v[0].cpu() for k,v in V.items()})
            if (i+2)%12==0:print(seed,i+2,time.ctime())
        with open(f'results/{seed}.csv','w',newline='') as f:
            wr=csv.writer(f);wr.writerow('seed,parent,ms,regime,arm,snr,phase,noise,change,deep,cleanSNR,beta,misfit,residual,bound'.split(','));wr.writerows(rows)
        check()
if __name__=='__main__':main()
