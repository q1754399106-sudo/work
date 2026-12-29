"""Run after audit_report_integrity.py. Render every paired result, including reversals."""
from pathlib import Path
import csv,json
p=Path(__file__).resolve().parents[1]
r=p/'results'
doc=json.loads((r/'p4_native_pair.json').read_text('utf-8'))
rows=list(csv.DictReader((r/'native_delta.csv').open(encoding='utf-8')))
assert len(rows)==160
s=['# P4 合成相位修正与 MATLAB 原生复验','',
'## 0 未通过项和限制','',
'P3 原 G3 和 G6 仍未通过。事后补充复验仅针对 P3 合成蒙特卡洛，未修改 P3 原始结果、实测 RTM、井震标定或 Teapot Dome 实验。P4.3 中幅相共同失配时，双重检查仍在 1,000 次中开启 923 次，其中 745 次重建误差上升。没有独立标定时不建议自动部署。','',
'弱衰减伴多次波的两个体制均以不补偿的平均重建误差最低。反射率共同漂移体制中，修正相位后确定性补偿仍不及不补偿。另有部分算子使用已知合成分布宽度（oracle），只作对照。合成真值保留了共同多次波，不能把误差降低解释为去多次波收益。','',
'## 1 方法和复现依据','',
f"实验使用 MATLAB {doc['version']}，用时 {doc['seconds']:.2f} 秒。8 种体制每种 2,000 次，修正前后复用相同的 16,000 个模拟样本，逐一比较 20 个算子。旧版与仓库 2f832e5 的 P3 原始摘要逐字段比对通过（数值容差 1e-8）。",
'',
'脚本 p4_native.m 第 31–32 行调用两次同种子实验。第 175 行正演频散相位为负，第 210–211 行把当前算子施加到留出块，第 267 行只在修正版共轭滤波器。复数共轭保留幅值，反转相位。原版的正演和补偿使用了同向相位，这是该合成代码的符号错误，不能直接外推到另一傅里叶约定或实测成像代码。','',
f"真值无噪声、无正则条件下的最大复数闭合误差由 {doc['legacy_closure']:.8g} 降到 {doc['fixed_closure']:.4g}。有噪声实验的 160 组幅度谱斜率误差保持不变。这解释了为什么只看频谱压平看不出这个相位错误。",'',
'## 2 关键对照','',
'下表为留出块平均相对 L2，越低越好。每一行均使用相同输入。未门控算子的固定不确定性宽度为 0.447，确定性算子的宽度为 0。不同算子未另行匹配实际增益。','',
'| 体制 | 不补偿 | 确定性原版 | 确定性修正 | α=0 原版 | α=0 修正 | α=0.5 修正 | α=0.5 均值无偏修正 |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for name,item in doc['legacy']['regimes'].items():
    a=item['variants']
    b=doc['fixed']['regimes'][name]['variants']
    vals=[a['R0_Eq'],a['ung_a0_det0'],b['ung_a0_det0'],a['ung_a0_fixed0447'],b['ung_a0_fixed0447'],b['ung_a050_med_fixed0447'],b['ung_a050_mu_fixed0447']]
    s.append('| '+name.split('_')[0]+' | '+' | '.join(f"{v['rel_L2_mean']:.5f}" for v in vals)+' |')
s.extend(['','反超与恶化核查：低噪窄分布中，旧版 α=0 略低于确定性误差，修正后确定性误差更低。高噪恒定 Q 下 α=0 比确定性低约 0.005。不能将均值微差当成显著优势，现有汇总没有保留配对差的逐次分布。','',
'## 3 全部结果','',
'本节按体制列出全部算子，完整精度见 results/native_delta.csv。列依次为平均相对 L2、均值标准误、谱斜率平均绝对误差、复谱实部归一化相关以及 L2 新减旧。每项各列出原版和修正版。全部估计统计、区间覆盖率和门控率保留在 results/p4_native_pair.json，两种版本一致。'])
for case in doc['legacy']['regimes']:
    subset=[x for x in rows if x['case']==case]
    s+=['','### '+case,'','|算子|旧 L2|新 L2|旧 SE|新 SE|旧斜率|新斜率|旧相关|新相关|ΔL2|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    keys=[a+'_'+b for b in ('rel_L2_mean','rel_L2_se','slope_mae_mean','cc_mean') for a in ('old','new')]+['delta_L2']
    for row in subset:
        s.append('| '+row['op']+' | '+' | '.join(f'{float(row[k]):.7g}' for k in keys)+' |')
    best=min(subset,key=lambda v:float(v['new_rel_L2_mean']))
    worse=sum(float(v['delta_L2'])>1e-10 for v in subset)
    above=sum(float(v['new_rel_L2_mean'])>float(subset[0]['new_rel_L2_mean'])+1e-10 for v in subset)
    s+=['',f"反超与恶化核查：修正后最低均值项为 {best['op']}，{worse} 项误差较自身原版上升，{above} 项高于不补偿。"]
(p/'RESULTS_ZH.md').write_text('\n'.join(s)+'\n',encoding='utf-8')
