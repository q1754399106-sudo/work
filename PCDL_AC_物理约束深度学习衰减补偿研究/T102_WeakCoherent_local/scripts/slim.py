from joint import *

class Inversion(nn.Module):
    """One trainable graph, one state_dict. No detached intermediate estimates."""
    def __init__(self,init_seed=None):
        super().__init__()
        if init_seed is None:
            self.encoder=T90('physics')
            self.dual=Correction()
            self.edge=Refiner('full')
            self.dip=Refiner('open')
        else:
            self.encoder,self.dual,self.edge,self.dip=upstream(init_seed)
        self.noise=Noise()
        self.gates=nn.Sequential(nn.Conv1d(14,24,7,padding=3),nn.SiLU(),
            nn.Conv1d(24,24,5,padding=4,dilation=2),nn.SiLU(),nn.Conv1d(24,2,5,padding=2))
        nn.init.normal_(self.gates[-1].weight,std=.002)
        nn.init.zeros_(self.gates[-1].bias)
        self.steps=nn.Parameter(torch.tensor([-2.7,-2.7]))

    def forward(self,y,q,ablate='',global_stats=None):
        a,w,profile,fine=inverse(len(y),*q)
        sigma,rho=self.noise(y) if global_stats is None else global_stats[:2]
        if ablate=='white':
            rho=rho*0
        pair,p=prepare(y,(a,w,profile))
        if global_stats is not None:
            p=torch.cat([p[:3],global_stats[2].expand_as(y)[None],p[4:]])
        weight=1/(1+12*sigma.square())
        def dc(x,i):
            r=a@x-y
            grad=a.T@precision(r,rho)
            return x-self.steps[i].sigmoid()*weight*grad/(1+rho).square()
        # Use the legacy scale in encoder context and learned AR scale in all updates.
        b=dc(self.encoder(pair,p),0)
        feat=torch.stack([b,pair[1],fine@(y-a@b),y,p[2],p[3],p[5]])
        z=self.dual(feat)
        r=y-a@z
        c=context(z,feat,fine@r)
        e=self.edge(c['full'])
        d=self.dip(c['open'])
        g0=protection(c)
        prior=torch.lerp(d,e,g0)
        raw=precision(y-a@prior,rho)/(1+rho).square()
        bp=fine@raw
        local=power(prior).add(.04).sqrt()
        hf=band(prior)

        # Matched-filter evidence in the observation domain and its backprojection.
        matched=wavelet(a.T@raw)
        reliability=power(band(y))/(power(band(y))+.17*sigma.square()+1e-6)
        inputs=torch.stack([prior/local,hf/local,bp/local,band(bp)/local,matched/local,
                (e-d)/local,g0,c['full'][8],c['full'][9],p[2],local.log1p(),reliability,
                sigma.expand_as(y)*5,rho.expand_as(y)])
        delta,gate=self.gates(inputs.permute(2,0,1)).permute(1,2,0)
        mixing=(g0+.35*gate.tanh()).clamp(0,1)
        low=torch.lerp(d,e,mixing)+.3*local*delta.tanh()
        return dc(low,1),None
