from run import *
@t.no_grad()
def main():
    check();ds=data();ms=models(61001)
    for p in [0,36,48,84,96,132]:
        s=[0,64,96][p//48]
        y,d,c,b,u,H,out=batch(ds,p,s)
        dp,q,ts=predict(ms,y,s)['E']
        prefix=constpre(s*.004/ts.clamp_min(1e-9),s)
        case=np.load(f'results/case{p}.npz')
        assert np.allclose(q[0].cpu(),case['estimate'])
        worst=0
        for k,z,h,o in [('pred',q,prefix,y),('swap',q.flip(0),prefix,y),('q60',q*0+60,prefix,y),('trueQ',100/b,prefix,y),('full',100/b,H,y-out),('noNoise',100/b,H,c-out)]:
            a=w.flat(z[:1]);v=w.flat(dp[:1]);obs=w.flat(o[:1])
            K,N=w.kernel(a,.004,125,0,1024,0)
            if s:K=K*h[:128]
            M=t.fft.irfft(K.conj().resolve_conj(),n=N)[...,:256].double()
            # Polynomial expansion of three anchored gradient steps
            B=M.mT@M+.1*t.eye(256,device='cuda',dtype=t.double)
            g=M.mT@(obs.double()[:,:,None]-M@v.double()[:,:,None])
            delta=.45*g-3*.15**2*(B@g)+.15**3*(B@(B@g))
            expected=(v.double()+delta.squeeze(-1)).T.cpu().numpy()
            err=np.linalg.norm(case[k]-expected)/np.linalg.norm(expected)
            assert err<1e-5,(p,k,err)
            worst=max(err,worst)
        print('polynomial check',p,worst)
if __name__=='__main__':main()
