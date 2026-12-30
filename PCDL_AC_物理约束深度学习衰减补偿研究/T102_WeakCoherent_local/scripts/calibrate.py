from model102 import *
def confidence(f):
    v=f[18,:,0]+.45*f[19,:,0]
    center=v[35:-35].median()
    scale=((v[35:-35]-center).abs().median()*1.4826).clamp_min(.09)
    z=(v-center)/scale
    return z
def calibrate(f,raw):
    z=confidence(f).clone()
    z[:40]=z[-40:]=-10
    peak=F.max_pool1d(z[None,None],21,1,10)[0,0]
    local=F.max_pool1d((f[3]+.4*f[4]).T[None],13,1,6)[0].T
    score=2.5*(peak[:,None]-4)+local+raw.tanh()
    wide=torch.sigmoid(8*(f[-1]-.45))
    g=wide+(1-wide)*score.sigmoid()
    return torch.logit(g,eps=1e-6)
if __name__=='__main__':
    from train102 import prep,data
    net=load(91)
    for i in range(20):
        y,t,q,ev,(f,pn)=prep(net,data(711,i))
        z=confidence(f).clone()
        z[:40]=z[-40:]=-10
        g=calibrate(f,net.detector(f,True)).sigmoid()
        hdr=[f[-1,0,0],z[350:470].max(),g[350:470].square().mean().sqrt()]
        typ='A' if ev is None else ('C' if ev.abs().sum() else 'B')
        if typ=='C':hdr+=[g[ev.abs()>.15].mean()]
        print(i,typ,*[round(float(v),3) for v in hdr],flush=True)


