import os
os.environ['OPENBLAS_NUM_THREADS']='3'
from operators import *
from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
colors=['#ad5721','#7060ae','#10799b','#108151','#808080','#121823']
allk=names+['KF500','G']
def write(file,rows):
    with open(file+'.csv','w',newline='',encoding='utf-8-sig') as out:
        w=csv.DictWriter(out,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def rel(a,b):return np.linalg.norm(a-b)/np.linalg.norm(b)
def gs(f,diag,ref=500):
    l=np.array(diag['relax_freqs_hz'])
    y=np.array(diag['y_l'])
    def modulus(v):
        z=1j*np.asarray(v)[...,None]
        return 1+np.sum(y*z/(z+l),axis=-1)
    s=np.sqrt(modulus(ref).real/modulus(f))
    return -2j*np.pi*f*(s-1)
def main():
    d=np.load('data.npz')
    x=d['x']
    L={k:matrix(k) for k in allk}
    G,diag=build_gsls_viscoelastic_matrix(N,dt,50)
    diag['legacy_rel']=rel(L['Legacy'],d['L'])
    assert diag['legacy_rel']<1e-11
    rng=np.random.default_rng(62001)
    a,b=rng.normal(size=(2,N))
    checks=[];table=[];curves=[]
    f=np.fft.rfftfreq(NF,dt)
    probe=np.arange(N)*dt
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for k,col in zip(allk,colors):
        M=L[k]
        adj=abs((M@a)@b-a@(M.T@b))/(np.linalg.norm(a)*np.linalg.norm(b))
        R=gs(f,diag) if k=='G' else rate(k,f)
        # independently apply Fourier integral to an arbitrary signal at selected rows
        ii=np.array([0,30,300,600,951,1199])
        expected=np.array([np.fft.irfft(np.exp(R*i*dt)*np.fft.rfft(a,NF),NF)[i] for i in ii])
        err=np.max(abs((M@a)[ii]-expected))
        assert err<1e-10 and adj<1e-12 and R.real.max()<1e-10
        ident=rel(matrix(k,np.inf),np.eye(N)) if k!='G' else None
        assert ident is None or ident<1e-10
        checks.append(dict(model=k,adjoint=adj,fft_error=err,infinite_Q_error=ident))
        ff=np.linspace(1,100,991)
        r=gs(ff,diag) if k=='G' else rate(k,ff)
        group=-1000*np.gradient(r.imag,ff)/(2*np.pi)
        for hz in [10,30,45,60,80]:
            i=np.argmin(abs(ff-hz))
            curves.append(dict(model=k,hz=hz,amp_1s=np.exp(r[i].real),phase_rad_1s=r[i].imag,group_ms_1s=group[i]))
        style={'color':col,'label':k,'lw':1.65,'ls':{'G':':','KJ':'--','KF500':'-.'}.get(k,'-')}
        for ax,v in zip(axes.flat,[20*r.real/np.log(10),r.imag,group]):
            ax.plot(ff,v,**style)
        for j in [200,600,1000]:
            z=(np.pi*30*(probe-j*dt))**2
            wave=(1-2*z)*np.exp(-z)
            out=M@wave
            imp=M[:,j]
            table.append(dict(model=k,t_ms=j,imp_peak_ms=np.argmax(abs(imp))-j,ricker_peak_ms=np.argmax(abs(out))-j,ricker_peak=out.max(),ricker_G_error=rel(out,G@wave),imp_G_error=rel(imp,G[:,j])))
            if j==1000:axes[1,1].plot(np.arange(N)-j,out,**style)
    axes[1,1].set_xlim(-45,65)
    for i,(ax,title) in enumerate(zip(axes.flat,['振幅变化（dB）','连续相位（rad）','相对群延迟（ms）','30 Hz 子波输出（输入峰值为 1）'])):
        ax.set_title(title,loc='left')
        ax.set_xlabel('频率（Hz）' if i<3 else '相对输入峰值（ms）')
        ax.grid(alpha=.18)
    axes[0,1].legend(ncol=2,fontsize=9)
    fig.suptitle('传播 1 秒时的算子响应   |   Q = 50，G 为三机制 GSLS',fontsize=15)
    fig.savefig('physics.png',dpi=155)
    write('pulses',table);write('frequency',curves);write('checks',checks)
    Path('diag.json').write_text(json.dumps(diag,indent=2))
    print(diag)
    cross=[]
    sim={k:m@x for k,m in L.items()}
    for k in allk:
        cross.append(dict(source=k,**{j:rel(sim[j],sim[k]) for j in allk}))
    write('cross',cross)
    sweep=[]
    for q in [30,50,80]:
        for ref in [30,500]:
            GG,dd=build_gsls_viscoelastic_matrix(N,dt,q,f_ref_hz=ref)
            for off in [0,.65]:
                if off==0: obs=GG@x
                else:
                    H=np.exp((probe[:,None]+off)*gs(f,dd,ref)+2j*np.pi*probe[:,None]*f)
                    obs=np.fft.irfft(H.conj(),n=NF,axis=1)[:,:N]@x
                row=dict(Q=q,GSLS_ref=ref,offset=off)
                for k in allk[:-1]:
                    row[k]=rel(matrix(k,q,off)@x,obs)
                sweep.append(row)
    write('sweep',sweep)
if __name__=='__main__':main()
