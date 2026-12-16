"""Power of v2 tier B/C gates with 4 seeds, assuming 2D behaves exactly like the 1D model; half-node density bias; storage."""
import numpy as np,os
import pk,bridge_theory as BT, gate_a as GA
R=GA.R; N=len(R); rng=np.random.default_rng(7299999); w='wide'; ib=2
for win,iw in(('mid',1),('wide',2)):
    X=R[:,iw,ib]; t=GA.tcal(X,(0,),.05)
    Y=X[:,0]; on=GA.on(Y[...,0,0],Y[...,0,1],t)      # seed,res,col,eta
    dl={(op,e):np.stack([np.stack([GA.dL(win,r,op,(0,0,10)[e],Y[:,ir,c,e,0,0],on[:,ir,c,e])[0] for c in range(4)],1) for ir,r in enumerate(GA.RES)],1) for op in('W1b20','UQWSym20') for e in(0,2)}
    L0=np.array([GA.LT[win,r,'W1b20',10][0] for r in GA.RES]); 
    for ns in(4,6,8,12,16):
        C=dict.fromkeys(('B3mean','B3sd','C1mean','C1max','C2_15pct','C2_CI_cell','C2_open','C2_all','B3_all','C1_all'),0); n=1500
        for _ in range(n):
            i=rng.choice(N,ns,replace=False); d=R[i,iw,ib,:,:,0,0,0,0]
            a=np.all(abs(d.mean(0))<=2.5); b=np.all(d.std(0,ddof=1)<=1.5*R[:,iw,ib,:,:,0,0,0,0].std(0)); C['B3mean']+=a; C['B3sd']+=b; C['B3_all']+=a&b
            m=all(dl[op,0][i].mean()<=.025 for op in('W1b20','UQWSym20')); x=all(dl[op,0][i].max()<=.15 for op in('W1b20','UQWSym20')); C['C1mean']+=m; C['C1max']+=x; C['C1_all']+=m&x
            p=q=o=True
            for c in(0,1):
                o&=on[i][:,:,c,2].mean()>=.5
                for op in('W1b20','UQWSym20'):
                    z=dl[op,2][i][:,:,c]; p&=z.mean()<=-.15*L0.mean(); k=z.ravel(); bt=k[rng.integers(0,k.size,(400,k.size))].mean(1); q&=np.quantile(bt,.975)<0
            C['C2_15pct']+=p; C['C2_CI_cell']+=q; C['C2_open']+=o; C['C2_all']+=p&q&o
        print(win,'flat t_cal %.2f seeds %d :'%(t,ns),' '.join('%s %.2f'%(k,v/n) for k,v in C.items()))
    print('   max single-cell worsening at eta=0 among open:',{op:'%.2f'%dl[op,0].max() for op in('W1b20','UQWSym20')},'P(cell>0.15) %.3f'%np.mean(dl['W1b20',0]>.15))
print('half-node arithmetic averaging of m_rho (v2 does not fix this): bias in 1000/Q, flat closed form, window centres')
for win in('std','wide'):
    W=pk.WINS[win]
    for r0 in(1.,-.5,-1.):
        def L(zc,avg):
            v=pk.VG(zc); k=2*np.pi*pk.FT[:,None]/np.cos(pk.TH)/v; h=10.; sy=lambda q:(2/h)*(9/8*np.sin(q*h/2)-np.sin(3*q*h/2)/24)/np.maximum(q,1e-12)
            kz=k*np.cos(pk.TH); kx=k*np.sin(pk.TH); c=np.cos(kz*h) if avg else 1.     # reflectivity Kz = 2 kz -> cos(Kz h/2)
            pat=(kz**2*sy(kz)**2-kx**2*sy(kx+1e-9)**2)/k**2*c
            return np.log(np.abs((1+r0)+(1-r0)*pat))
        print(win,'B/A',r0,{('avg' if a else 'exact half-node sampling'):[round(1e3*float(pk.design(W,r)[0]@(L(sum(W[r])/2,a)-L(sum(W['anc'])/2,a)).ravel()),2) for r in('res1','res2')] for a in(True,False)})
g=191*561*8/1e9
print('per-shot products GB/freq/dataset %.3f -> 76 f x 4 seeds x 6 datasets = %.0f GB ; J0,J1,J2 instead: %.1f GB (10 datasets)'%(g*136,g*136*76*4*6,g*3*76*4*10))
