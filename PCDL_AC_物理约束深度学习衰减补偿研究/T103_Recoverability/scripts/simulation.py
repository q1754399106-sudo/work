from data103 import *
from criterion import estimate
def generate(i,kind,seed):
    r=np.random.default_rng(i+seed)
    t=.002*np.arange(501)[:,None]
    x=np.arange(128)[None,:]
    tau=r.uniform(.79,.87)+r.uniform(.004,.021)*np.sin(x/r.uniform(13,34)+r.uniform(0,6))+.00012*(x-64)
    tau+=r.choice([-1.,1.])*r.uniform(.006,.026)*(x>r.integers(35,95))
    d=r.choice([-1.,1.])*wav(t-tau,r.uniform(30,40),r.uniform(-30,30))
    bg=0
    for j in range(12):
        b=.05+.078*j+.008*np.cos(x/21+j)
        bg+=r.normal()*wav(t-b,r.uniform(6,10.5),r.uniform(-20,20))
    bg/=bg.std()
    clean=op()@bg
    obs=noise(clean,kind,seed+10000+i)
    return obs,d,bg
def sim(num,seed):
    rows=[]
    for i in range(num):
        kind=['white','ar','native'][i%3]
        y,d,bg=generate(i,kind,seed)
        target=spectrum(d)
        for a in [0.,.5,.8,1.2]:
            proposal,diag=estimate(y+op()@(a*d))
            pred=spectrum(proposal)
            response=np.vdot(target,pred).real/norm(target)**2/max(.5,a)
            rows.append(dict(i=i,kind=kind,amp0=a,**diag,proposal=response,accepted_response=response*diag['accepted']))
    return rows
if __name__=='__main__':
    test='--test' in sys.argv
    rows=sim(120 if test else 24,1034700 if test else 1030300)
    save(RESULT/('independent.csv' if test else 'dev.csv'),rows)
    for a in [0.,.5,.8,1.2]:
        print(a,np.mean([[r[k] for k in ['z','accepted','proposal','accepted_response']] for r in rows if r['amp0']==a],0),flush=True)

