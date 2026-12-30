from pathlib import Path
from collections import defaultdict
import csv, numpy as np
from scipy.stats import binomtest,wilcoxon
HOME=Path(__file__).resolve().parents[1]
R=HOME/'results'
PREV=HOME.parent/'T102_WeakCoherent/results'
def read(p):
    with p.open() as fp:return list(csv.DictReader(fp))
def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def calc(path):
    out=defaultdict(lambda:defaultdict(list))
    for r in read(path/'paired_raw.csv'):
        for k,v in r.items():
            if v and k not in ('seed','case','model','section'):
                out[r['section'],r['model'],k][int(r['case'])].append(float(v))
    return {k:np.array([np.mean(g[i]) for i in sorted(g)]) for k,g in out.items()}
def build():
    d=calc(R)
    old={(r['section'],r['metric']):float(r['mean']) for r in read(PREV/'summary.csv') if r['model']=='full'}
    save(R/'summary.csv',[dict(section=k[0],model=k[1],metric=k[2],n=len(v),mean=v.mean(),median=np.median(v)) for k,v in d.items()])
    def n(sec,k,m='full'):return d[sec,m,k].mean()
    def key(m,k):return d['new_ar_0.5',m,k]
    gains=key('full','response')-key('T101','response')
    metrics=['response','null_ratio','false_vs_event','response_error']
    variants=['T101','reject','direct','full']
    save(R/'events.csv',[dict(event=i+1,model=m,**{k:key(m,k)[i] for k in metrics}) for m in variants for i in range(12)])
    v=read(R/'independent.csv')
    rows=[]
    for kind in ['all','ar','native','white']:
        for a in [0.,.5,.8,1.2]:
            group=[r for r in v if float(r['amp0'])==a and (kind=='all' or r['kind']==kind)]
            ok=sum(int(r['accepted']) for r in group)
            direct=sum(int(r['accepted'])*int(r['direct']) for r in group)
            low,high=binomtest(ok,len(group)).proportion_ci()
            rows.append(dict(noise=kind,amp=a,count=len(group),passed=ok,ci_low=low,ci_high=high,
                             direct=direct,projection=np.mean([float(r['accepted_response']) for r in group])))
    save(R/'rates.csv',rows)
    lines=['# T10.3 弱相干高频可恢复性评测','',
        '本版是冻结 T10.1 后的统计校正器。没有重新训练骨干。只处理频谱证据不足且满足适用条件的记录。通过检验的波形包含子波模型推断的高频，解释时应与直接频带证据分开。详见 [数学判据](METHOD_ZH.md)。','',
        '## 12 个旧弱事件的同噪注入回归','',
        '深部 0.70–1.00 s 加 Hann 窗，以 40–70 Hz 复谱计算同相响应。用有无事件两次输出之差投影至已知注入真值。幅度为 0.5 倍背景标准差，15 dB、AR(1) 系数 0.75。先对同一事件的 3 个权重种子平均，再对事件等权平均。','',
        '|版本|同相响应|背景振幅比|背景误差 / 注入能量范数|差分波形相对误差|','|---|---:|---:|---:|---:|']
    for m in variants:
        lines.append('|'+m+'|'+'|'.join(f'{key(m,k).mean():.5f}' for k in metrics)+'|')
    lines+=['',f"full 对比 T10.1 平均增量为 {gains.mean()*100:+.2f} 个百分点，{sum(gains>0)}/12 改善。中位增量 {np.median(gains)*100:+.2f} 个百分点，双侧配对 Wilcoxon 检验 p = {wilcoxon(gains).pvalue:.4g}。背景振幅比的分母为无注入背景的高频范数，在极低背景能量时对谱泄漏敏感。另报背景误差与注入事件的范数比，不替换原门槛。",'',
        '## 新样本，仅检验判据模块','',
        '120 个平滑独立背景，每个测试无注入和三个幅度档，同噪实现。每类噪声 40 个。区间为逐档二项精确 95% 区间。直接确认须同时通过主检验和 40–70 Hz 检验。投影为接受后物理模板相对注入真值的同相响应，拒绝计零。此处未经过最终输出滤波或基线回退。','',
        '|相对幅度|接受数|接受率|95% 区间|直接确认数|平均同相响应|','|---|---:|---:|---:|---:|---:|']
    for r in rows[:4]:
        lines.append(f"|{r['amp']}|{r['passed']}/120|{r['passed']/120:.2%}|{r['ci_low']:.2%} – {r['ci_high']:.2%}|{r['direct']}|{r['projection']:.2%}|" if r['amp'] else f"|0，虚警|{r['passed']}/120|{r['passed']/120:.2%}|{r['ci_low']:.2%} – {r['ci_high']:.2%}|{r['direct']}|不适用|")
    lines+=['','![检验结果](diagnostic.png)','','## 跨道相关噪声压力测试','']
    st=read(R/'stress.csv')
    for kind,label in [('all','全频相关'),('inband','仅 19–68 Hz 相关')]:
        group=[r for r in st if r['kind']==kind]
        lines.append(f"* {label}，相邻道相关系数设为 0.55。裸检验误报 {sum(int(r['test']) for r in group)}/30，启用相关性保护后新增误报 {sum(int(r['after_corr_guard']) for r in group)}/30。")
    lines+=['','保护触发时回退原模型，不代表原模型没有噪声。测试场景有限，空间相关随深度变化时仍可能漏检。','',
        '## 标准剖面、Viking 与 Volve','',
        '标准剖面用固定输入及原掩码。Viking 是初始速度生成的合成记录。Volve 为实测 10177 测线 303 道，数据摘要已核验，原始记录无无衰减真值，报告晚段高频增益。再衰减实验以原实测波形为相对真值。T10.2 列读取归档，T10.1 与 T10.3 在本次复算。启用数指进入统计分支的记录数，未启用时完全保留 T10.1。','',
        '|条件|指标|T10.1|T10.2|T10.3|启用数|','|---|---|---:|---:|---:|---:|']
    dec=read(R/'decisions.csv')
    for s in dict.fromkeys(r['section'] for r in dec):
        if (s,'full','all_db') not in d and not s.startswith('field'):continue
        if s.startswith('field'):keys=['late_hf_gain','residual']
        elif s.startswith(('held','new')):keys=['response','response_error','null_ratio']
        elif s.startswith('viking'):keys=['all_db','hf_db','hf_ratio']
        elif s.startswith('repeat'):keys=['all_db','hf_db','hf_ratio']
        else:keys=['all_db','deep_db','hf_db','weak_db']
        g=[r for r in dec if r['section']==s]
        for k in keys:
            lines.append(f"|{s}|{k}|{n(s,k,'T101'):.5f}|{old[s,k]:.5f}|{n(s,k):.5f}|{sum(int(r['active']) for r in g)}/{len(g)}|")
    lines+=['','## 研发轨迹与失败记录','',
        '首轮模型受强浅部频谱泄漏影响。第二轮将同一深部窗用于观测和正演子波，带内相关噪声在压力测试中出现 30/30 误报。最终版统一局部噪声谱估计并增加带内跨道检查。前两轮原始结果单独归档，三轮使用不同的独立合成确认集。Viking 和 Volve 均为开发回归。','',
        '|版本|旧 12 例响应|Viking 最弱相关响应|Viking 相关背景振幅比|Volve 再衰减重采样高频 dB|','|---|---:|---:|---:|---:|']
    for k,folder in [('首轮',R/'first'),('修窗',R/'windowed'),('最终',R)]:
        c=calc(folder)
        lines.append('|'+k+'|'+'|'.join(f'{c[s,"full",t].mean():.5f}' for s,t in [('new_ar_0.5','response'),('held_ar_0.65','response'),('viking_ar','hf_ratio'),('repeat_native','hf_db')])+'|')
    u=calc(R/'unguarded')
    lines+=['','## 强制启用单反射模板的对照','',
        '无保护版本取消适用范围检查，保留振幅检验。原实测记录没有真值，只比较晚段增益。','',
        '|记录|指标|保留保护|取消保护|','|---|---|---:|---:|']
    for sec,k in [('control','hf_db'),('marmousi','hf_db'),('viking_ar','hf_ratio'),('field_50','late_hf_gain'),('repeat_native','hf_db'),('repeat_white','hf_db')]:
        lines.append(f"|{sec}|{k}|{n(sec,k):.4f}|{u[sec,'full',k].mean():.4f}|")
    lines+=['','![Viking 局部波形](viking.png)','',
      '图用整道频谱的 40–70 Hz 矩形频带展示，六幅共用色标。评分仍使用加窗的深部时段，图不用于计算得分。','',
      '回退选择在部分数据上会同时遮蔽有效反射。新增合成确认集中通过适用范围检查的情况记录在 results/coverage.csv。Viking 中央段与 Volve 不能据此宣称性能改善。']
    checks={'平均增量至少 15 个百分点':gains.mean()>=.15,'至少 10 个事件改善':sum(gains>0)>=10,'背景振幅比不超过 0.30':key('full','null_ratio').mean()<=.3,
        'Viking 最弱相关噪声响应至少 15%':n('held_ar_0.65','response')>=.15,
        'Viking 两类噪声整体降幅不超过 0.30 dB':all(n(s,'all_db')>=n(s,'all_db','T101')-.30 for s in ['viking_ar','viking_white']),
        '标准剖面整体及高频降幅不超过 0.15 dB':all(n(s,k)>=n(s,k,'T101')-.15 for s in ['marmousi','control'] for k in ['all_db','hf_db'])}
    lines+=['','## 约定门槛','']+[f"* {k}　{'通过' if v else '未通过'}" for k,v in checks.items()]
    lines+=['','通过全部门槛。' if all(checks.values()) else '未通过全部门槛。保留 T10.1 为主基线。']
    (HOME/'RESULTS_ZH.md').write_text('\n'.join(lines).replace('无无衰减真值','缺少未衰减真值'),encoding='utf8')
    return d
if __name__=='__main__':build()

