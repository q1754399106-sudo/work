from pair import *
from diagnose import plt
def read():
    rows=[]; hist={}
    for p in sorted(out.glob('*.json')):
        r=json.loads(p.read_text())
        seq=r.pop('history')
        assert len(seq)==30
        z=np.load(p.with_suffix('.npy'))
        a=seq[-1]
        for k,v in metrics(z).items():assert abs(v-a[k])<1e-5
        typ='joint' if r['mode']=='joint' else ('pair' if r['init']!=0 else 'fixed')
        target=truth(r['src'],r['k'])
        row=dict(tag=p.stem,arm=typ,**r,target=target,error=abs(target-a['u']),**a)
        rows.append(row); hist[(r['src'],r['k'],typ,r['w'],round(r['init']) if typ=='joint' else 0)]=seq
    assert len({r['hash'] for r in rows if r['src']=='G'})==1
    write('scores',rows)
    return rows,hist
def draw(rows,h):
    data=list(csv.DictReader(open('paired.csv',encoding='utf-8-sig')))
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    v=np.array([-3,0,3])
    a=ax[0,0]
    a.plot(v,v,':',c='#777777',label='理想估计')
    for w,col in [(4,'#22629a'),(1,'#c15b26')]:
        vals=[h[str(i),'KJ','joint',w,0][-1]['u'] for i in v]
        a.plot(v,vals,'o-',color=col,label=f'单观测，权重 {w}')
    est=np.array([[float(r['estimate']) for r in data if r['src']==str(i)] for i in v])
    a.errorbar(v,est.mean(1),yerr=est.std(1),fmt='s--',c='#088268',label='双观测，3 个噪声种子')
    a.set(xlabel='注入偏差（ms/s）',ylabel='估计偏差（ms/s）',xticks=v)
    a.set_title('KJ 能否识别偏差方向？',loc='left');a.legend(fontsize=9)
    a=ax[0,1]
    for w,i,col in [(4,-2,'#8378ad'),(4,0,'#22629a'),(4,2,'#088268'),(1,0,'#c15b26')]:
        a.plot(range(31),[i]+[r['u'] for r in h['G','KJ','joint',w,i]],color=col,label=f'权重 {w}，初值 {i}')
    a.axhline(truth('G','KJ'),ls=':',color='#222222',label='30 Hz 等效目标')
    a.set(xlabel='训练轮数',ylabel='估计偏差（ms/s）')
    a.set_title('GSLS 观测下的 KJ 参数轨迹',loc='left');a.legend(ncol=2,fontsize=8)
    for a,metric,title in zip(ax[1],['snr','amp'],['GSLS 补偿信噪比（dB）','逐道振幅相对误差（%）']):
        for j,(typ,w,col,label) in enumerate([('fixed',4,'#969eaa','固定 4'),('joint',4,'#22629a','联合 4'),('joint',1,'#c15b26','联合 1'),('pair',4,'#088268','双观测 4')]):
            y=[h['G',k,typ,w,0][-1][metric]*(100 if metric=='amp' else 1) for k in ['Legacy','Wang','KJ']]
            a.bar(np.arange(3)+.2*(j-1.5),y,width=.18,label=label,color=col)
        a.set_xticks(range(3),['Legacy','Wang','KJ'])
        a.set_ylim(0,a.get_ylim()[1]*1.2)
        a.legend(ncol=4,fontsize=8,loc='upper center')
        a.set_title(title,loc='left')
    for a in ax.flat:a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
    fig.suptitle('B4 相位基准校准实验  |  Marmousi-II m330，第 30 轮',fontsize=15)
    fig.savefig('result.png',dpi=165)
    lines=['# B4 校准实验结果','','偏差及绝对误差单位为 ms/s，信噪比单位为 dB。双观测先估偏差再固定训练，表中初值即互谱估计。','']
    for title,rs in [('GSLS 主对照',[r for r in rows if r['src']=='G' and (r['init']==0 or r['arm']=='pair')]),('KJ 偏差注入',[r for r in rows if r['src']!='G']),('KJ 初值敏感性',[r for r in rows if r['src']=='G' and r['k']=='KJ' and r['arm']=='joint' and r['w']==4])]:
        lines+=['## '+title,'','|算子|方法|权重|初值|目标|终值|绝对误差|整体|深部|复杂区|振幅误差 %|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in sorted(rs,key=lambda a:(a['arm'],-a['w'],a['target'],a['init'])):
            label={'fixed':'固定','joint':'联合','pair':'双观测'}[r['arm']]
            lines.append(f"|{r['k']}|{label}|{r['w']}|"+'|'.join(f"{r[k]:.3f}" for k in ['init','target','u','error','snr','deep','complex'])+f"|{100*r['amp']:.2f}|")
        lines.append('')
    Path('TABLES.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':
    rows,h=read()
    print(len(rows))
    if len(rows)==20:draw(rows,h)
