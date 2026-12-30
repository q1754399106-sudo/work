from tables import *
def render(d):
    def n(sec,k,m='full'):return d[sec,m,k].mean()
    check=json.loads((R/'checks.json').read_text())
    weak='new_ar_0.5'
    def g(m,k):return n(weak,k,m)
    def change(section,k):return n(section,k)-n(section,k,'T101')
    lines=['# T10.2 弱相干高频恢复实验','',
        '**结论为 No-Go。保留 T10.1 作回归基线，T10.2 仅作研究候选。** 去校准版和校准版都没有同时满足响应与背景门槛。按预登记止损，不对盲测反复调参。','',
        '## 先看最弱事件与误补偿','',
        '同一背景和同一噪声各推理两次，只有第二次加入经 Q 正演的已知反射。用两次输出之差在注入真值上的实部投影除以真值能量计算同相响应。深部取 0.70–1.00 s 加 Hann 窗后统计 40–70 Hz。理想响应为 100%，响应只反映投影，不保证波形准确。','',
        '|模型|同相响应|比 T10.1 增加的百分点|改善事件数|背景振幅比|背景误差 / 弱事件|响应相对误差|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m in MODELS:
        diff=d[weak,m,'response']-d[weak,'T101','response']
        lines.append(f"|{m}|{g(m,'response'):.2%}|{diff.mean()*100:+.2f}|{sum(diff>0)}/12|{g(m,'null_ratio'):.3f}|{g(m,'false_vs_event'):.3f}|{g(m,'response_error'):.3f}|")
    diff=d[weak,'full','response']-d[weak,'T101','response']
    lines+=['',f"预登记要求至少 +15 个百分点、至少 10/12 改善且背景比 ≤0.30。按事件做双侧 Wilcoxon 配对检验，p = {wilcoxon(diff).pvalue:.4g}。同一事件的 3 个种子先平均。背景比使用未注入输出高频范数除以纯背景参考高频范数，该参考极弱时比值很敏感。另列按注入事件归一的误差作为事后诊断，不替换门槛。",'','![事件与误补偿](response.png)','',
        '## 反超与恶化核查','',
        '|场景与指标|T10.1|T10.2|变化|本项最优|','|---|---:|---:|---:|---|']
    for sec,keys in [('control','all_db hf_db weak_db jump_error'),('marmousi','all_db hf_db weak_db'),('BlindFault','all_db hf_db phase_deg'),('packets','weak_db'),('viking_white','all_db hf_ratio'),('viking_ar','all_db hf_ratio'),('held_ar_0.65','response response_error'),('held_white_0.65','response response_error'),('repeat_native','hf_db hf_ratio'),('repeat_white','hf_db hf_ratio')]:
        for k in keys.split():
            def cost(m):
                v=n(sec,k,m)
                if k.endswith('_db'):return -v
                if k in ('response','hf_ratio'):return abs(v-1)
                return v
            best=min(MODELS,key=cost)
            lines.append(f"|{sec} · {k}|{n(sec,k,'T101'):.4f}|{n(sec,k):.4f}|{change(sec,k):+.4f}|{best}|")
    lines+=['',f"BlindFault 为 6 幅独立断层构造，每幅含 3 种噪声，先对同一地质构造平均。相对仅保留旧门控的 pruned，full 整体与高频 SNR 分别变化 {n('BlindFault','all_db')-n('BlindFault','all_db','pruned'):+.3f} 和 {n('BlindFault','hf_db')-n('BlindFault','hf_db','pruned'):+.3f} dB。标准剖面、Viking 及旧 24 波包属于回归评测。Marmousi2 无断点标注，无跳变得分。高频振幅比以靠近 1 为保幅，Viking 接近零的参考频带还要结合整体 SNR 看待。",'','![标准深部](sections.png)','',
        '## Q 失配与实测边界','',
        '用前两幅盲测断层模型，相关噪声保持相同。斜率是相对正确 Q 每增加 10 个百分点绝对失配的高频 SNR 变化，单位 dB。相位为按参考谱能量加权的绝对角差。','',
        '|真值与假定 Q|整体 dB|深部 dB|高频 dB|高频振幅比|相位误差 °|斜率|','|---|---:|---:|---:|---:|---:|---:|']
    for sec in ['Q50_35','Q50_40','Q50_50','Q50_60','Q50_65','Q70_true','Q70_50']:
        slope='—'
        if sec.startswith('Q50') and sec!='Q50_50':
            slope=f"{(n(sec,'hf_db')-n('Q50_50','hf_db'))*5/abs(float(sec[-2:])-50):+.3f}"
        lines.append('|'+sec+'|'+'|'.join(f'{n(sec,k):.3f}' for k in ['all_db','deep_db','hf_db','hf_ratio','phase_deg'])+'|'+slope+'|')
    lines+=['', 'Q 低估 30% 时出现严重误补偿。深部高频振幅超出真值，波形误差能量也超过信号能量，不宜在 Q 不确定时直接解释。Q70 指真实 Q 从 70 线性降到 35。T10.2 仍需外给 Q。Volve 10177 原始 SEG-Y 道数据摘要已核对，303 道从 4 ms 重采样到 2 ms，截取 1.5–2.5 s。缺少未衰减真值，原始数据只报告晚段高频增益。再衰减实验以处理前实测波形作相对参考，每种噪声 3 次。','',
        '|假定 Q|T10.1|T10.2|','|---|---:|---:|']
    for q in (40,50,60):
        sec=f'field_{q}'
        lines.append(f"|{q}|{n(sec,'late_hf_gain','T101'):.2f}×|{n(sec,'late_hf_gain'):.2f}×|")
    lines+=['','## 模型与实验范围','',
        '使用 T10.1 的三个归档权重初始化，移除旧末端卷积的 detail 和 rel 两个输出。冻结主干，仅训练频谱掩码和新增门控。每个种子 240 步，三种版本同初始掩码、数据流和优化器，常规、平滑负例、错断事件占 55%、20%、25%。B/C 使用平滑背景全局标准差作为幅度单位。C 类注入为 0.4–1.0 倍，损失包括复谱投影、空区能量与检测监督。采用固定末步权重，验证损失有波动，无法确认收敛。','',
        '门控使用经 Q 算子传播的 28、38、50 Hz 子波，噪声谱白化后以解析内积沿 5 个斜率提取 5 道和 11 道复相干证据。保留双侧与单侧最大值。no_asym 将单侧通道置零后重训。no_hardguard 使用学习得分和固定特征偏置，取消额外校准与增益帽。full 加入按时窗中位数及绝对偏差估计的固定校准和低噪声频谱上限，校准没有联合训练。pruned 使用 T10.1 原规则。新增分支也改变了输出频带交叉处理，因此相对 pruned 的差异包含多项改变。','',
        '校准只在查看合成开发样本后设定，独立盲测种子 10291201。新弱注入用 12 个独立低频背景，分别叠加 0.5、0.8、1.2 倍标准差的事件，固定 15 dB、AR(1)=0.75。与旧结果对比时须区分噪声、幅度和时间窗。配对检验为探索性统计，未做多重校正。','',
        '|模型|参数|CPU 整幅双视图平均秒数|','|---|---:|---:|']
    for m in ['T101','pruned','full']:
        lines.append(f"|{m}|{check[m+'_params']}|{np.mean(check[m+'_seconds']):.2f}|")
    lines+=['','耗时为本机单线程预热后两次测量，并行任务可能影响结果。批量评分用 GPU 全宽共享冻结主干，独立推理用 CPU 分块。两者存在微小数值差，见 results/checks.json。全部指标见 [TABLES.md](TABLES.md)，逐事件数据见 [event_pairs.csv](results/event_pairs.csv)。','']
    (ROOT/'RESULTS_ZH.md').write_text('\n'.join(lines).replace('缺少未衰减真值','缺少未衰减真值'),encoding='utf8')
if __name__=='__main__':render(run())


