"""Identify inputs for which coherent rescue can change the original time gate."""
from assess101 import *
from coherent import rescue
def run():
    net=restore101(91)
    def test(name,data,q=50.):
        y=torch.Tensor(data)
        y=y/y.std()
        _,p,pn=net.statistics(y)
        f=torch.fft.rfftfreq(len(y),DT)
        k=(f>=43)&(f<=62)
        sup=((p[k].mean()/(pn[k].mean()+1.e-10)-1.08)/.95).clamp(0,1)
        if sup<1:
            a=inverse(501,q,q)[0]
            win=rescue(y,a,pn)
            print(name,round(float(sup),2),round(float(win.mean()),3),round(float(win[350:].mean()),3),flush=True)
    for name in ('control','marmousi'):
        d=load_case(name)
        test(name,d['observed'])
        for j,c in enumerate((80,240,400)):
            clean=d['attenuated'][:,c-40:c+40]
            for rho in (0.,.75):
                for h in range(2):
                    noise=lfilter([1],[1,-rho],np.random.default_rng(26000000+100*j+h).normal(size=clean.shape),axis=0)
                    test(f'{name}_{j}_{rho}_{h}',clean+noise*norm(clean)/norm(noise)*10**(-15/20))
    for j in range(24):
        y,_,q,_=probe(j)
        test('packet'+str(j),y,q)
    for ar in [True,False]:
        test('Viking'+str(ar),viking(ar)['observed'])
    y=np.load(OUT/'local_input.npy')
    test('field',y)
    clean=inverse(501,50.,50.)[0].numpy()@y
    for j in range(3):
        for k,n in [('native',resample_poly(np.random.default_rng(845009+j).normal(size=(251,y.shape[1])),2,1,axis=0)[:501]),('white',np.random.default_rng(845109+j).normal(size=y.shape))]:
            test(k+str(j),clean+n*norm(clean)/norm(n)*10**(-15/20))
if __name__=='__main__':run()
