from analyze import *
groups['freq7']=['W'+str(i) for i in [0,1,3,4,6,7,9]]
groups['phase3']=['W'+str(i) for i in [2,5,8]]
stats=[]
for g in ['freq7','phase3','Q','N','QN','W','all30','PLag','PI']:
    for m,b in ([('Lag','I')] if g.startswith('P') else [('Lag','I'),('D','I'),('Full','D'),('Full','I')]):
        for f,bf in [(30,30)]+([('matched',30)] if g=='freq7' and m=='Full' and b=='I' else []):
            if f=='matched':b=m
            r=dict(group=g,model=m,freq=f,base=b,base_f=bf)
            for k in ['mae','SNR']:
                a=get(g,m,f,k);v=a-get(g,b,bf,k)
                r[k]=a.mean();r[k+'delta']=v.mean();r[k+'lo'],r[k+'hi']=ci(v);r[k+'wins']=int(sum(v< -1e-5 if k=='mae' else v>1e-5))
            stats.append(r)
save('contrast.csv',stats)
for r in stats:
    if r['group'] in ['freq7','QN','PI','PLag','all30']:print(*[round(float(v),3) if isinstance(v,float) else v for v in r.values()])
