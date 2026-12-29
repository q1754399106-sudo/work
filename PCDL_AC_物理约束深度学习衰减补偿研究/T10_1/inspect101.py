from challenge import *
from coherent import evidence,rescue
ref=heldout()
net=restore101(91)
x=np.arange(ref.shape[1])
u=(np.pi*38*(DT*np.arange(501)[:,None]-.84-.015*np.sin(x/23)))**2
packet=(1-2*u)*np.exp(-u)*ref.std()
a=inverse(len(ref),50.,50.)[0]
clean=a.numpy()@ref
def show(k,y):
    y=torch.Tensor(y/y.std())
    _,p,pn=net.statistics(y)
    h,_=evidence(y,a,pn)
    gate=rescue(y,a,pn,None,None)
    print(k,np.round([h[350:].max(),gate[350:].mean(),gate[380:450].max(),gate[400:440].mean()],4))
for name in ('viking_white','viking_ar'):
    show(name,np.load(VAL/(name+'.npz'))['observed'])
for rho in [0.,.75]:
    noise=lfilter([1],[1,-rho],np.random.default_rng(8710201).normal(size=ref.shape),axis=0)
    y=clean+noise*norm(clean)/norm(noise)*10**(-15/20)
    for amp in [0,.65,1.4]:show(str(rho)+'_'+str(amp),y+a.numpy()@(amp*packet))
