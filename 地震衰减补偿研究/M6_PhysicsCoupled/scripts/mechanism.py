from eval import *
import physics_jointq as p
import datasets_multisurvey as ds
def paired():
    rows=[];rng=np.random.default_rng(63212)
    for i in range(6):
        depth=[110,158,199][i%3]
        refl=np.zeros((256,128));refl[depth]=1;refl[32]=.4
        phase=[-25,0,35][i%3];bw=[.85,1.25][i//3]
        def pair(f,q):
            w=p.rotate_wavelet_phase(p.generalized_ricker_wavelet(f,.004,bw),.004,phase)
            d=ds._convolve_section_wavelet(refl,w)
            a=p.build_attenuation_matrix(256,.004,q)@d[:,0]
            local=abs(np.fft.rfft(a[depth-38:depth+38]))
            return a,local/np.linalg.norm(local)
        a,r=pair(23,115)
        candidates=[(f,*pair(f,34)) for f in range(28,44)]
        f,b,s=max(candidates,key=lambda z:z[2]@r)
        noise=rng.normal(size=refl.shape)
        for q,f0,y in [(115,23,a),(34,f,b)]:
            rows.append((y[:,None]/rms(y)+.03*noise,dict(pair=i,depth=depth,phase=phase,bw=bw,f=f0,q=q,similarity=r@s)))
    return rows

@t.no_grad()
def run(stage,root):
    test=np.load(root/(stage+'.npz'))
    pairs=paired();xp=features(t.tensor(np.stack([a for a,m in pairs]),device=dev,dtype=t.float))
    rows=[];wave=[]
    for arch in ['M2','M4']:
        for seed in cfg[stage]:
            for arm in ['base','full']:
                name=f'{stage}_{arch}_{arm}_{seed}';net=loadnet(name)
                b=t.cat([net(a)['beta_hat'] for a in xp.split(4)])
                for j,(_,m) in enumerate(pairs):
                    k=m['depth']
                    wave.append(dict(name=name,**m,qhat=float((100/b[j,k-8:k+8]).mean())))
            for i in range(0,len(test['D_obs']),4):
                if stage!='pilot' and i%60>=8:continue
                y,d,bt=[t.tensor(test[k][i:i+4],device=dev) for k in ['D_obs','D_sta','beta_true']]
                o=net(features(y));q=100/o['beta_hat']
                def smooth(q):return t.nn.functional.avg_pool2d(q,15,1,7,count_include_pad=False)
                local=q.clone();local[:,65:131,40:88]*=.7
                rng=t.Generator(device=dev).manual_seed(78201+i)
                err=t.rand(q.shape,device=dev,generator=rng)*.4-.2
                fields={'pred':q,'true':100/bt,'constant':t.full_like(q,60),'random':q*(1+err),'smooth':smooth(q),'shift':t.cat([q[:,:,:1].expand(-1,-1,10),q[:,:,:-10]],2),'local':local}
                for pct in [-30,-20,-10,-5,5,10,20,30]:fields[str(pct)]=q*(1+pct/100)
                for mode,Q in fields.items():
                    z=solve(o['d0'],Q,y,net.steps,chunk=128)
                    for j in range(len(y)):
                        def norm(v):return float(v[j].norm())
                        rows.append(dict(name=name,idx=i+j,mode=mode,snr=20*math.log10(norm(d)/norm(z-d)),start=20*math.log10(norm(d)/norm(o['d0']-d)),relative=norm(z-o['d_hat'])/norm(o['d_hat']),beta=norm(100/Q-bt)/math.sqrt(bt[j].numel())))
            print(name,flush=True)
    save(Path('results',stage+'_interventions.csv'),rows)
    save(Path('results',stage+'_confusion.csv'),wave)
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))
