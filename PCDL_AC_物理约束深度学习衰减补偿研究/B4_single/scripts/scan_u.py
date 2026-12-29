from single import *
from diagnose import write,plt
@torch.no_grad()
def sweep():
    rows=[]
    for src in ['-3','0','3']:
        m,Y,P,C,T,scale,lat,F,h=setup(src,'KJ',62001)
        root=Path('baseline')/(src+'_KJ_joint_4_0.00_62001')
        assert h==json.loads(Path(str(root)+'.json').read_text())['hash']
        m.load_state_dict(torch.load(str(root)+'.pt',map_location=dev,weights_only=True))
        m.eval()
        op=Operator('KJ')
        for v in np.arange(-6,6.1,.5):
            ctx=context(op,tensor(v),Y,T)
            zz=[];base=0.
            for tile in tiles:
                i,j,a,b=tile
                z=predict(m,Y,P,C,ctx,tile)
                zz.append(z)
                d=(((ctx['A']@z-Y[:,i+a:i+b])*T[:,None])**2).sum(0).mean()
                base+=d+.005*z.abs().sum(0).mean()+.01*(z.square().sum(0)+1e-12).sqrt().mean()+lat*models.dip_steered_lateral_loss(z,P[:,i+a:i+b],C[:,i+a:i+b])+4*models.oob_nullspace_loss(z,.001,F)
            full=torch.cat(zz,1)
            p=sum(priors(z,'P') for z in zz).item()/8
            s=sum(priors(z,'S') for z in zz).item()/8
            base=base.item()/8
            rows.append(dict(src=src,u=v,base=base,P=p,S=s,PS=base+p+s,PSR=base+p+s+.1*v*v,snr=metrics(full.cpu().numpy()*scale)['snr']))
    write('sweep',rows)
    fig,ax=plt.subplots(3,3,figsize=(12,9),layout='constrained',sharex=True)
    for j,src in enumerate(['-3','0','3']):
        part=[r for r in rows if r['src']==src]
        v=[r['u'] for r in part]
        for i,keys in enumerate([['P','S'],['base','PS','PSR'],['snr']]):
            for k,col in zip(keys,['#186a98','#d56630','#17876f']):
                y=np.array([r[k] for r in part])
                ax[i,j].plot(v,y if i==2 else y-y.min(),label=k,color=col)
                print(src,k,v[y.argmax() if i==2 else y.argmin()])
            ax[i,j].axvline(float(src),ls=':',color='#252525')
            ax[i,j].grid(alpha=.15)
            if j==0:ax[i,j].legend(fontsize=8)
        ax[0,j].set_title(f'注入 {src} ms/s')
        ax[2,j].set_xlabel('候选校正量（ms/s）')
    for a,l in zip(ax[:,0],['单项损失减最小值','总损失减最小值','真值评分（dB）']):a.set_ylabel(l)
    fig.suptitle('固定原 B4 网络，扫描 25 个校正量  |  虚线为真实偏差')
    fig.savefig('sweep.png',dpi=155)
if __name__=='__main__':sweep()
