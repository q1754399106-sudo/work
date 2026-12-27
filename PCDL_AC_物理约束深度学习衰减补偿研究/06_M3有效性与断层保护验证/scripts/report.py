"""Build report only after all paired experiments and reproducibility checks pass."""
import numpy as np
import csv,json,shutil
from queue_h import ROWS,ROOT,WORK,check,read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

DEST=ROOT/'results'
ARMS=['M0','M3','POST4']
INDEX=np.random.default_rng(62001).integers(0,16,(20000,16))
def stats(x,y=None,level=.975):
    x=np.array(x)
    means=x[INDEX].mean(1)
    estimate=x.mean()
    if y is not None:
        y=np.array(y)
        assert min(y)>1e-8
        means=100*(1-means/y[INDEX].mean(1))
        estimate=100*(1-estimate/y.mean())
    a=(1-level)/2
    return (estimate,*np.quantile(means,[a,1-a]))
def fmt(s):
    return '%.4f [%.4f, %.4f]'%s

def make(data,worst):
    def arr(key,arm='M3',snr=5,h=None,ep='100',policy='tile',pos=110):
        batch='H1' if h is None else 'H2' if pos==110 else 'H3'
        items=[(int(r['noise_seed']),j['metrics'][ep][policy][key]) for j in data
            if (r:=j['row'])['batch']==batch and r['arm']==arm and int(r['snr_db'])==snr
            and (h is None or int(r['throw_ms'])==h and int(r['fault_left_idx'])==pos)]
        assert len(items)==(4 if batch=='H3' else 16)
        return np.array([v if v is not None else np.nan for _,v in sorted(items)])
    def diff(k,base='M0',**opts):
        return arr(k,**opts)-arr(k,base,**opts)
    cells=[(s,h) for s in [5,15] for h in [30,60]]
    def pooled(k,a,policy='tile'):
        return np.mean([arr(k,a,s,h,policy=policy) for s,h in cells],axis=0)
    def reduction(base='M0',policy='tile',level=.975):
        return stats(pooled('E_both','M3',policy),pooled('E_both',base,policy),level)
    def location(a):
        return pooled('E_both',a)-pooled('E_far',a)
    d=diff('snr_fault')
    sn=stats(d)
    full=stats(diff('snr_fault',policy='full'))
    re=reduction()
    fr=reduction(policy='full')
    loc=stats(location('M0')-location('M3'),level=.95)
    wins=int((d>0).sum())
    improved=sum(diff('E_both',snr=s,h=h).mean()<0 for s,h in cells)
    bad=sum(int(arr('n_failed_picks',a,s,h).sum()) for a in ['M3','M0'] for s in [5,15] for h in [0,30,60])
    safety=lambda base:all(diff(k,base,snr=s).mean()>=-.1 for k in ['snr_blind','snr_gentle'] for s in [5,15]) and all(diff('abs_lag_ms_p95',base,snr=s).mean()<=1 for s in [5,15]) and diff('snr_fault',base,snr=15).mean()>=-.1
    geom=lambda base:all(diff(k,base,snr=s,h=h).mean()<=limit for k,limit in [('throw_abs_err_ms',1),('peak_rel_amp_err',.02),('near_err',.02)] for s,h in cells)
    flat=lambda base:all(diff('snr_full',base,snr=s,h=0).mean()>=-.1 and arr('throw_abs_err_ms','M3',s,0).mean()<=1 and diff('jump',base,snr=s,h=0).mean()<=.02 for s in [5,15])
    far=100*(pooled('E_far','M3').mean()/pooled('E_far','M0').mean()-1)
    h1=sn[0]>=.1 and sn[1]>0 and wins>=12 and safety('M0') and full[0]>0
    h2=re[0]>=10 and re[1]>0 and improved>=3 and loc[1]>0 and far<=2 and geom('M0') and flat('M0') and bad==0 and fr[0]>0
    post=stats(diff('snr_fault','POST4'),level=.95)
    postE=reduction('POST4',level=.95)
    ok=lambda v:'通过' if v else '未通过'
    line=[f'# PCDL-AC 第六轮实验报告｜M3 有效性与阶跃断层保护',
        f'**固定第 100 轮，M3 对 M0。** 低信噪比恢复判据{ok(h1)}，断层保护判据{ok(h2)}。5 dB 复杂区 SNR 平均变化 {sn[0]:+.4f} dB，错误延拓 E 降低 {re[0]:+.2f}%（负值表示恶化）。',
        f'共 420 次拟合，H0 两次独立启动的 SNR 最大偏差 {worst:.7f} dB。H1、H2 按 16 个种子配对，各工况等权。主指标括号内为 97.5% 种子重采样区间，辅助比较用 95%。',
        '## H1　复杂区恢复',
        f'5 dB 配对差 {fmt(sn)} dB，{wins}/16 为正，中位数 {np.median(d):.4f} dB。整幅推理 {fmt(full)} dB。盲道、缓层、时移及 15 dB 复杂区保护条件{ok(safety("M0"))}。',
        '| 输入 dB | 方法 | 盲道 | 缓层 | 时移 P95 (ms) | 复杂区 50 轮 | 100 轮 | 180 轮 | 模拟选模 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in [5,15]:
        for a in ARMS:
            vals=[arr(k,a,s).mean() for k in ['snr_blind','snr_gentle','abs_lag_ms_p95']]+[arr('snr_fault',a,s,ep=e).mean() for e in ['50','100','180','selected']]
            line[-1]+=f'\n| {s} | {a} | '+' | '.join(f'{v:.4f}' for v in vals)+' |'
    line+=['![Seed pairs](results/h1.png)','## H2　断层保护',
           f'E 降幅 {fmt(re)}%，改善 {improved}/4 格。整幅推理降幅 {fmt(fr)}%。近远区改善差 {fmt(loc)}，远区误差变化 {far:+.2f}%。几何及振幅条件{ok(geom("M0"))}，零断距条件{ok(flat("M0"))}，M0 和 M3 失败拾取 {bad} 次。',
           '|输入 dB|断距 ms|方法|近区 E|远区 E|断距误差 ms|峰值相对误差|真窗误差|失败拾取|\n|---|---|---|---:|---:|---:|---:|---:|---:|']
    for s in [5,15]:
        for h in [0,30,60]:
            for a in ARMS:
                v=[arr(k,a,s,h).mean() for k in ['E_both','E_far','throw_abs_err_ms','peak_rel_amp_err','near_err']]
                line[-1]+=f'\n|{s}|{h}|{a}|'+'|'.join('—' if not np.isfinite(z) else f'{z:.5f}' for z in v)+f'|{int(arr("n_failed_picks",a,s,h).sum())}|'
    line+=['![Fault errors](results/h2.png)','![Sections](results/sections.png)','![Fidelity](results/fidelity.png)',
           '## POST4 与接缝复核',
           f'M3 对 POST4 的复杂区增量为 {fmt(post)} dB，E 降幅为 {fmt(postE)}%。逐层放置额外收益的判据分别为{ok(h1 and post[1]>0 and safety("POST4"))}、{ok(h2 and postE[1]>0 and geom("POST4") and flat("POST4"))}。未通过不能推断两者等效。']
    for pos in [95,110,145]:
        a,b=[arr('E_both',m,5,30,pos=pos)[:4].mean() for m in ['M0','M3']]
        line.append(f'左道号 {pos}，前四种子平均 E 从 {a:.5f} 变为 {b:.5f}。')
    line.append(f'固定 110 断面，将推理接缝移至断面后，5 dB、30 ms 的 M3−M0 平均 E 差为 {diff("E_both",h=30,policy="shift").mean():+.5f}。')
    for a in ARMS:
        fits=[j for j in data if j['row']['arm']==a]
        line.append(f'{a} 共 {len(fits)} 次，训练合计 {sum(j["train_s"] for j in fits)/3600:.2f} 小时，显存峰值 {max(j["peak_vram_mb"] for j in fits):.0f} MB。')
    line+=['## 解释范围','仅覆盖 Q=50、同一 Marmousi-II 窗口和规则阶跃模型。相同输入的不同随机实现不代表不同工区。断距拾取使用真值附近的搜索窗，不能代表自动断层检测能力。H3 只作敏感性检查。',
           '[预登记方案](PLAN_ZH.md) · [原始指标](results/metrics.json.gz) · [环境与文件哈希](results/freeze.json) · [数据镜像](https://zenodo.org/records/23469300)']
    return '\n\n'.join(line)+'\n',arr

def plots(arr):
    def save(name):
        plt.tight_layout()
        plt.savefig(DEST/name,dpi=160,bbox_inches='tight')
        plt.close()
    fig,ax=plt.subplots(figsize=(9,4))
    for ep in ['50','100','180','selected']:
        ax.plot(range(1,17),arr('snr_fault',ep=ep)-arr('snr_fault','M0',ep=ep),marker='o',lw=2 if ep=='100' else 1,label=ep)
    ax.axhline(0,color='black',lw=.8)
    ax.set(xlabel='Seed index',ylabel='M3 minus M0 (dB)',title='Complex traces | 5 dB')
    ax.legend(ncol=4)
    save('h1.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    cells=[(5,30),(5,60),(15,30),(15,60)]
    for ax,k in zip(axes,['E_both','E_far']):
        for i,a in enumerate(ARMS):
            ax.bar(np.arange(4)+(i-1)*.25,[arr(k,a,s,h).mean() for s,h in cells],.24,label=a)
        ax.set_xticks(range(4),[f'{s} dB\n{h} ms' for s,h in cells])
        ax.set_title('Near fault' if k=='E_both' else 'Far control')
        ax.legend()
    save('h2.png')
    for a in ARMS:
        get=lambda key:np.concatenate([arr(key,a,s,h) for s,h in cells])
        plt.scatter(get('throw_abs_err_ms'),get('peak_rel_amp_err'),alpha=.55,label=a)
    plt.xlabel('Throw error (ms)')
    plt.ylabel('Peak relative amplitude error')
    plt.legend()
    save('fidelity.png')
    from run_h import dataset
    rows=[r for r in ROWS if r['pair_id']=='H2_5_30_110_61001_1']
    d=dataset(rows[0])
    x=d['D_sta']
    panels=[x,d['D_obs']]+[np.load(WORK/'fits'/r['run_id']/'100.npy') for r in rows]
    fig,axes=plt.subplots(2,5,figsize=(14,6),sharex=True,sharey=True)
    for j,(a,label) in enumerate(zip(panels,['Truth','Observed']+ARMS)):
        for i,b in enumerate([a,a-x]):
            ax=axes[i,j]
            ax.imshow(b[550:681,94:127],cmap='seismic',vmin=-.8,vmax=.8,aspect='auto',extent=[93.5,126.5,680.5,549.5])
            ax.axvline(110.5,c='0.3',ls=':',lw=.8)
            for side in [np.arange(107,111),np.arange(111,115)]:
                actual=30*(side[0]>110)
                for lag,color in [(actual,'#128361'),(30-actual,'#d78511')]:
                    ax.plot(side,600+.3*(side-110)+lag,color=color,lw=1.4)
            ax.set_title(label if i==0 else 'Residual')
            if j==0:ax.set_ylabel('Time (ms)')
    fig.suptitle('Seed 61001 | 5 dB | 30 ms | green: true, orange: wrong arrival')
    save('sections.png')

if __name__=='__main__':
    import gzip
    worst=check(ROWS)
    data=[read(r) for r in ROWS]
    DEST.mkdir(exist_ok=True)
    txt,arr=make(data,worst)
    plots(arr)
    with gzip.open(DEST/'metrics.json.gz','wt',encoding='utf8') as out:
        json.dump(data,out,allow_nan=False)
    shutil.copyfile(WORK/'freeze.json',DEST/'freeze.json')
    (ROOT/'RESULTS_ZH.md').write_text(txt,encoding='utf8')
