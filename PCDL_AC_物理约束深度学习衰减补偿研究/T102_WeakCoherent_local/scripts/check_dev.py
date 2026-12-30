from train102 import *
net=load(91)
for i in range(20):
    y,t,q,ev,(feat,pn)=prep(net,data(711,i))
    g=net.detector(feat,True).sigmoid().detach()
    typ='A' if ev is None else ('C' if ev.abs().sum() else 'B')
    hdr=[feat[-1,0,0],feat[18,350:].max(),g.mean(),g[350:].square().mean().sqrt(),g[350:].max()]
    if typ=='C':
        on=ev.abs()>.15
        hdr+=[g[on].mean(),feat[18][on].mean(),feat[19][on].mean(),feat[20][on].mean()]
    print(i,typ,*[round(float(v),3) for v in hdr],flush=True)

