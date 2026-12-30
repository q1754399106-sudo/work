"""Share identical frozen trunk outputs between heads on a single input only."""
from model102 import *
import net101,slim,joint,model102,time
from joint import load10
from calibrate import calibrate
DEV='cuda' if torch.cuda.is_available() else 'cpu'
@lru_cache(16)
def op(n,a,b):
    with torch.device('cpu'):
        return tuple(v.to(DEV) for v in inverse(n,a,b))

class Replay(nn.Module):
    def __init__(self,z):
        super().__init__()
        self.z=z
        self.i=0
    def forward(self,y,*args):
        lo=max(0,self.i-16)
        self.i+=96
        return self.z[:,lo:lo+y.shape[1]],None

class Suite:
    def __init__(self,s):
        torch.backends.cudnn.allow_tf32=False
        self.t10=load10(s,'mixed').to(DEV)
        self.models={'T101':restore101(s).to(DEV),**{m:load(s,m).to(DEV) for m in ['full','no_asym','pruned']}}
        self.core=self.models['full'].core
        self.counts={k:sum(p.numel() for p in m.parameters()) for k,m in self.models.items()}
        for m in self.models.values():
            for k,v in self.core.state_dict().items():
                old=m.core.state_dict()[k]
                if old.shape!=v.shape:old=old[[0,2]]
                assert torch.equal(v,old)
        for module in [net101,slim,joint,model102]:module.inverse=op
    def view(self,y,q):
        out={}
        stats,_,pn=self.models['full'].statistics(y)
        z=self.core(y,q,'no_hf',stats)[0]
        f=evidence(y,q,pn)
        for k,m in self.models.items():
            saved=m.core
            replay=Replay(z)
            replay.noise=saved.noise
            m.core=replay
            if k in ['pruned','T101']:
                out[k]=m(y,q)[0]
            else:
                u=Adaptive.forward(m,y,q,'no_guard')[0]
                logits=m.detector(f,k=='full')
                out[k]=combine(u,calibrate(f,logits),y,pn)
                if k=='full':
                    out['no_hardguard']=combine(u,logits,y,pn,True)
            m.core=saved
        out['T10']=self.t10(y,q)[0]
        return out
    @torch.inference_mode()
    def __call__(self,arr,q=(50.,50.)):
        with torch.device(DEV):
            y=torch.as_tensor(np.ascontiguousarray(arr),dtype=torch.float32,device=DEV)
            sc=y.std()
            a=self.view(y/sc,q)
            b=self.view(-y.flip(1)/sc,q)
            return {k:((v-b[k].flip(1))*.5*sc).cpu().numpy() for k,v in a.items()}

if __name__=='__main__':
    y=np.random.default_rng(56).normal(size=(501,128))
    model=Suite(91)
    for _ in range(4):
        t=time.time()
        out=model(y)
        print(DEV,time.time()-t,model.counts,flush=True)


