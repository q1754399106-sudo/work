"""A7, constant-Q tests. No reference data loaded during inversion."""
from common import *
from init_q import estimate,A
from functools import lru_cache
from scipy.optimize import minimize_scalar
t.set_default_dtype(t.float64)
cases=['control','marmousi']
# All iterative estimators start at the same covariance fit.
# (waveform solver, magnitude, phase, statistical penalty on Q, update Q)
modes={'A6.1':('LW',0,0,0,False),'LW_full':('LW',1,1,1,True),
       'CG_fixed':('CG',0,0,0,False),'no_amp':('CG',0,1,1,True),
       'no_phase':('CG',1,0,1,True),'no_stat_Q':('CG',1,1,0,True),
       'A7':('CG',1,1,1,True),'CG55':('CG',0,0,0,False),'CG50':('CG',0,0,0,False)}
def tf(y):
    # 128 ms Hann window, 32 ms stride, 2-79 Hz, traces retained
    win=t.hann_window(64,device=y.device,dtype=y.dtype)
    v=t.stft(y.T,128,hop_length=16,win_length=64,window=win,center=True,pad_mode='constant',return_complex=True)
    return v[:,1:21,:]/win.norm()
@lru_cache(maxsize=64)
def lwstep(q):
    return 1/float(t.linalg.matrix_norm(A(100/q).cpu(),2))**2
def cg5(H,y,r,reg):
    # 5 steps restarted block-global CG on regularized normal equations
    def M(z):return H.T@(H@z)+reg*z
    e=H.T@y-M(r);p=e;old=e.square().sum()
    for i in range(5):
        d=M(p);alpha=old/(p*d).sum().clamp_min(1e-30)
        r=r+alpha*p;e=e-alpha*d;new=e.square().sum()
        p=e+(new/old.clamp_min(1e-30))*p;old=new
    return r
class Problem:
    def __init__(self,y):
        self.y=y;self.freq=30.;self.db=15.
        self.W=wmat(t.tensor([self.freq],device=dev))[0]
        self.q0,self.profile=estimate(y,self.freq,self.db)
        self.noise=y.square().mean()/(1+10**(self.db/10))
        self.signal=y.square().mean()-self.noise
        self.Y=tf(y)
        a=self.Y.abs().square()
        self.weights=a/(a+self.noise)
        self.weights=self.weights/(self.weights*a).sum()
        # Fixed scales throughout the test. Statistical penalty expressed per sample.
        self.base=self.stat(A(100/self.q0)@self.W)
    def stat(self,H):
        C=H@H.T;C=C*(self.signal/C.diagonal().mean())
        C.diagonal().add_(self.noise)
        L=t.linalg.cholesky(C)
        z=t.linalg.solve_triangular(L,self.y,upper=False)
        return float(2*L.diagonal().log().mean()+z.square().mean())
    def parts(self,q,x):
        op=A(100/q)
        Z=tf(op@x)
        mag=(Z.abs()-self.Y.abs()).square()
        # 2 |Z| |Y| (1-cos(delta)) avoids angle discontinuities
        phase=2*(Z.abs()*self.Y.abs()-(Z*self.Y.conj()).real)
        return np.array([float((self.weights*mag).sum()),float((self.weights*phase).sum()),self.stat(op@self.W)-self.base])
    def run(self,mode):
        solver,amp,phase,stat,update=modes[mode]
        y=self.y;q=float(mode[2:]) if mode in ('CG55','CG50') else self.q0;x=y;r=t.zeros_like(y)
        w=np.array([amp,phase,stat],dtype=float)
        history=[]
        for k in range(5,31,5):
            op=A(100/q);start=q
            if solver=='LW':
                step=lwstep(q)
                for _ in range(5):x=x-step*(op.T@(op@x-y))
            else:
                H=op@self.W
                reg=self.noise*H.square().sum()/N/self.signal
                r=cg5(H,y,r,reg);x=self.W@r
            before=self.parts(q,x)
            if update and k<30:
                # Local search in log Q, frozen X. Accept only non-increasing objective.
                low=max(20,q/1.10);high=min(150,q*1.10)
                opt=minimize_scalar(lambda u: w@self.parts(np.exp(u),x),
                    bounds=(np.log(low),np.log(high)),method='bounded',options={'xatol':1e-5})
                if opt.fun < w@before:q=float(np.exp(opt.x))
            after=self.parts(q,x)
            assert w@after<=w@before+1e-10
            history.append(dict(model=mode,k=k,Q_before=start,Q_after=q,amp=after[0],phase=after[1],stat=after[2],
                    obj_before=w@before,obj_after=w@after,relative_residual=float((A(100/q)@x-y).norm()/y.norm())))
        return x.cpu().numpy(),history
@t.no_grad()
def main():
    history=[]
    for case in cases:
        obs=np.load(root.parent/'Section_v1'/case/'observed.npy')
        pb=Problem(t.tensor(obs,device=dev))
        print(case,'init',pb.q0)
        assert obs.shape==(501,481)
        for mode in modes:
            z,h=pb.run(mode)
            np.save(root/f'{case}_{mode}.npy',z)
            history.extend([dict(case=case,**v) for v in h])
            print(case,mode,[round(v['Q_after'],4) for v in h])
            if mode=='A6.1':
                np.testing.assert_allclose(z,np.load(root.parent/'A6_v1'/f'{case}_A6.1_0.npy'),atol=1e-9)
        write('paths.csv',history)
if __name__=='__main__':main()

