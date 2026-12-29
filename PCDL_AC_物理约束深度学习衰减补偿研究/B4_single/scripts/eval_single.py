from single import *
from diagnose import write,plt
arms=['B','P','S','R','PS','PSR','PSRA']
cases=['-3','0','3']
def collect():
    rows=[];seqs={};hs={}
    for path in list(out.glob('*.json'))+list(Path('baseline').glob('*.json')):
        r=json.loads(path.read_text())
        a=r.get('arm','B');src=r['src'];w=r['w']
        seq=r['history']
        assert len(seq)==30 and r['seed']==62001
        assert hs.setdefault(src,r['hash'])==r['hash']
        z=np.load(path.with_suffix('.npy'))
        for k,v in metrics(z).items():assert abs(v-seq[-1][k])<1e-5
        t=int(src);u=seq[-1]['u']
        seqs[a,w,src]=seq
        rows.append(dict(arm=a,w=w,target=t,abs_error=abs(t-u),hit=int(abs(t-u)<=.5),**seq[-1],tag=path.stem,sha=r['hash']))
    write('scores',rows)
    groups=[]
    for w,aa in [(4,arms),(1,['B','PSRA'])]:
        for a in aa:
            rs=sorted([r for r in rows if r['arm']==a and r['w']==w],key=lambda r:r['target'])
            if len(rs)!=3:continue
            u=[r['u'] for r in rs]
            sn=[r['snr'] for r in rs]
            mae=np.mean([r['abs_error'] for r in rs])
            groups.append(dict(arm=a,w=w,neg=u[0],zero=u[1],pos=u[2],mae=mae,slope=(u[2]-u[0])/6,hits=sum(r['hit'] for r in rs),sn_neg=sn[0],sn_zero=sn[1],sn_pos=sn[2],mean_snr=np.mean(sn)))
            print(a,w,*np.round(u,3),round(mae,3))
    write('groups',groups)
    return rows,groups,seqs
def draw(rows,groups,seqs):
    assert len(groups)==9 and len(rows)==27
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    cols=['#536172','#b65631','#3370ae','#8c6398','#9e7430','#168887','#142f52']
    for j,w in enumerate([4,1]):
        a=ax[0,j]
        a.plot([-3,3],[-3,3],'k:',label='理想估计')
        for i,arm in enumerate(arms):
            if (arm,w,'0') not in seqs:continue
            a.plot([-3,0,3],[seqs[arm,w,t][-1]['u'] for t in cases],'-o',c=cols[i],label=arm,alpha=.9)
        a.set(xticks=[-3,0,3],ylim=(-3.6,3.7),xlabel='注入偏差（ms/s）',ylabel='估计偏差（ms/s）')
        a.legend(ncol=3,fontsize=8,loc='lower right')
        a.set_title(f'带外权重 {w}，第 30 轮',loc='left')
    a=ax[1,0]
    for s,c in zip(cases,['#196b98','#444444','#d06829']):
        a.plot(range(31),[0]+[r['u'] for r in seqs['PSRA',4,s]],label='注入 '+s,color=c)
    a.set(xlabel='训练轮数',ylabel='估计偏差（ms/s）')
    a.legend(fontsize=8)
    a.set_title('完整约束组的参数轨迹，权重 4',loc='left')
    a=ax[1,1]
    a.barh(arms,[g['mae'] for g in groups[:7]],color=cols)
    for i,r in enumerate(groups[:7]):a.text(r['mae']+.025,i,f"{r['mae']:.3f}",va='center')
    a.set_xlim(0,2.8);a.invert_yaxis();a.set_xlabel('三档偏差平均绝对误差（ms/s）')
    a.set_title('估计误差，权重 4  |  恒估零为 2.000',loc='left')
    a.axvline(2,color='black',linestyle=':')
    for a in ax.flat:a.grid(alpha=.15);a.set_axisbelow(True)
    fig.suptitle('B4 单观测相位校准  |  P 零相位先验，S 反射稀疏，R 参数正则，A 交替更新')
    fig.savefig('summary.png',dpi=160)
    lines=['# 第 30 轮结果','','偏差与 MAE 单位为 ms/s。命中指绝对误差不超过 0.5 ms/s。斜率为两端估计差除以 6，理想值 1。','',
    '|组别|带外权重|估计 −3|估计 0|估计 +3|MAE|斜率|命中|SNR −3|SNR 0|SNR +3|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        lines.append(f"|{g['arm']}|{g['w']}|"+'|'.join(f"{g[k]:.3f}" for k in ['neg','zero','pos','mae','slope'])+f"|{g['hits']}/3|"+'|'.join(f"{g[k]:.3f}" for k in ['sn_neg','sn_zero','sn_pos'])+'|')
    Path('TABLES.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':
    rows,groups,seqs=collect()
    if len(groups)==9:draw(rows,groups,seqs)
