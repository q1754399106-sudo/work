from pathlib import Path
import sys,gzip,shutil,json,csv,statistics as st
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent/'scripts'))
from queue_h import ROOT,WORK,ROWS,read,result,check,inputs,digest
dst=ROOT/'results'
dst.mkdir(exist_ok=True)
raw=dst/'metrics_89.json.gz'
if (WORK/'freeze.json').exists():
    rows=[r for r in ROWS if result(r).exists()]
    counts=Counter(r['pair_id'] for r in rows)
    assert len(rows)==89 and check([r for r in rows if counts[r['pair_id']]==3])==0
    data=[read(r) for r in rows]
    shutil.copyfile(WORK/'freeze.json',dst/'freeze.json')
    raw.write_bytes(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
data=json.loads(gzip.decompress(raw.read_bytes()))
assert len(data)==89
for p in inputs():
    assert digest(p)==json.loads((dst/'freeze.json').read_text())[p.relative_to(ROOT).as_posix()],p
for j in data:
    assert j['epochs_run']==len(j['trace'])==180
    for k in ('input_hash','truth_hash','init_hash','n_params'):
        assert len({u[k] for u in data if u['row']['pair_id']==j['row']['pair_id']})==1
out=[]
for j in data:
    r=j['row'].copy()
    for ep in ['50','100','180','selected']:
        for k,v in j['metrics'][ep]['tile'].items():
            if not isinstance(v,list): r[ep+'_'+k]=v
    r.update(best_epoch=j['best_epoch'],train_s=j['train_s'],peak_vram_mb=j['peak_vram_mb'])
    out.append(r)
with (dst/'runs_89.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in out for k in r)))
    w.writeheader()
    w.writerows(out)
def avg(a,s,k='snr_fault',h=None,ep='100',pol='tile',limit=61004):
    return st.mean(j['metrics'][ep][pol][k] for j in data if (r:=j['row'])['batch']==('H1' if h is None else 'H2') and r['arm']==a and int(r['noise_seed'])<=limit and int(r['snr_db'])==s and (h is None or int(r['throw_ms'])==h))
arms=['M0','M3','POST4']
def e(a,k='E_both',pol='tile'):
    return st.mean(avg(a,s,k,h,pol=pol) for s in [5,15] for h in [30,60])
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(f'{v:.5f}' if isinstance(v,float) else str(v) for v in r)+' |' for r in rows])
def single(a,seed):
    return next(j['metrics']['100']['tile']['snr_fault'] for j in data if j['row']['arm']==a and j['row']['noise_seed']==str(seed) and j['row']['batch']=='H1' and j['row']['snr_db']=='5')
def pair(seed):
    x,y,z=[single(a,seed) for a in arms]
    return [seed,x,y,z,y-x,y-z]
def fault(s,h):
    x,y,z=[avg(a,s,'E_both',h) for a in arms]
    return [s,h,x,y,z,100*(1-y/x)]
md=f"""# 第六轮阶段报告｜M3 的低信噪比恢复与断层保护

**已完成 89/420 次拟合，训练已取消。** 本报告固定在这 89 次结果，未经训练的任务没有填补或外推。第 100 轮分块推理为预登记主评价。数据仅覆盖 Q=50 的 Marmousi-II 单一窗口和合成阶跃断层。

**结论**　M3 在低信噪比复杂区有小幅、依赖训练轮次的收益。当前样本不支持把逐层更新称作稳定的断层保护机制。若以错误延拓为优先指标，末端更新 POST4 目前均值更低。

## 1　样本与对照

| 批次 | 完成 / 计划 | 解释 |
|---|---:|---|
| H0 重复性 | 12 / 12 | 两档信噪比 × 三组 × 两次独立启动，工程种子不参与效果统计 |
| H1 复杂区 | 23 / 96 | 5 dB 四个完整三组配对；15 dB 三个完整配对，61004 仅有 M0 和 M3 |
| H2 阶跃断层 | 54 / 288 | 种子 61001–61003，各有两档噪声、三种断距和三个方法 |
| H3 断面位置变化 | 0 / 24 | 未验证 |

三组共享四级 T4、X1 和倾角引导的横向损失。M0 不做额外显式更新，M3 在每级 X1 后做一步，POST4 在末级连续做四步，均从头训练。每组均有 {data[0]['n_params']:,} 个可训练参数。复杂区按横向速度变化筛选整道，不等同于断面。

H0 的第 50、100、180 轮和模拟选模检查点上，盲道及复杂区 SNR 最大重复差为 **0 dB**。89 份记录均有 180 轮日志。29 个完整三组配对与 1 个双组配对的输入、真值及初始化哈希组内一致。源码及方案与训练时冻结清单一致。已完成训练计时合计 {sum(j['train_s'] for j in data)/3600:.2f} 小时，不含中断任务和等待时间。

## 2　H1：第 100 轮的收益能否持续？

以下单位为 dB。按每行可用种子求均值，15 dB 的 POST4 只与共同种子直接比较。

{table(['输入','方法','种子数','盲道','复杂区','缓层','整幅推理复杂区','绝对时移 P95（ms）'],[[s,a,3 if s==15 and a=='POST4' else 4,avg(a,s,'snr_blind'),avg(a,s),avg(a,s,'snr_gentle'),avg(a,s,pol='full'),avg(a,s,'abs_lag_ms_p95')] for s in [5,15] for a in arms])}

在 15 dB 的共同三个种子上，M0、M3、POST4 的复杂区均值依次为 13.636、13.699、13.531 dB。加入 61004 后，M3 对 M0 的四种子配对增益为 +0.049 dB。

### 5 dB 复杂区逐种子配对

{table(['种子','M0','M3','POST4','M3−M0','M3−POST4'],[pair(i) for i in range(61001,61005)])}

M3 对 M0 四次均为正，平均 **+0.133 dB**。对 POST4 平均 +0.067 dB，只有两次领先。尚不能把全部收益归因于更新放置位置。

### 5 dB 不同训练轮次

{table(['轮次','M0','M3','POST4','M3−M0'],[[ep,*[avg(a,5,ep=ep) for a in arms],avg('M3',5,ep=ep)-avg('M0',5,ep=ep)] for ep in ['50','100','180','selected']])}

selected 为模拟第五轮早停与选模规则。到第 180 轮，M3 对 M0 的平均增益缩小到 +0.036 dB；按模拟选模结果反而低约 0.058 dB。第 100 轮的增益超过预设 0.10 dB 点估计目标，但未完成 16 种子验证，不能宣告 H1 通过。

## 3　H2：错误延拓与振幅保真

断面位于第 110、111 道之间。近区取两侧各 4 道，统计对盘反射错误延拓到本盘的到时附近 ±6 ms 残差能量，以真事件窗口能量归一化后开方，记为 E。E 越低越好。降幅为 100 × (1 − M3 / M0)，正值表示改善。

{table(['输入 dB','断距 ms','M0 E','M3 E','POST4 E','M3 降幅 %'],[fault(s,h) for s in [5,15] for h in [30,60]])}

四格等权后，M3 的近区 E 下降 **1.03%**，只改善 3/4 格，距离 10% 目标较远。POST4 下降 **3.32%**。低信噪比、60 ms 断距下 M3 有轻微恶化。

{table(['方法','近区 E','远区 E','近减远','断距误差 ms','峰值相对误差','真窗相对误差'],[[a,e(a),e(a,'E_far'),e(a)-e(a,'E_far'),e(a,'throw_abs_err_ms'),e(a,'peak_rel_amp_err'),e(a,'near_err')] for a in arms])}

远区 E 同样降低，M3 相对 M0 的近远差只缩小 {e('M0')-e('M0','E_far')-e('M3')+e('M3','E_far'):.6f}。因此，整体降噪也可能解释一部分变化。第 100 轮的 H2 主推理没有失败拾取。整幅与移动推理接缝后的 M3 平均近区 E 分别为 {e('M3',pol='full'):.6f}、{e('M3',pol='shift'):.6f}，这项复核没有改变训练时的断面位置，无法替代 H3。

### 零断距连续层检查

零断距时错误窗口与真实事件重合，E 无定义。下表报告全幅 SNR、表观断距及归一化振幅跳变。

{table(['输入 dB','方法','全幅 SNR（dB）','表观断距 ms','振幅跳变'],[[s,a,avg(a,s,'snr_full',0),avg(a,s,'throw_abs_err_ms',0),avg(a,s,'jump',0)] for s in [5,15] for a in arms])}

## 4　结论边界与复核入口

当前只有 3–4 个正式种子，不做预登记的 16 种子显著性裁决。不同道、不同轮次及 H0 重复启动均未作为额外独立样本。现有证据支持保留 M0 与 POST4 对照，不足以推荐 M3 替代基线，也不能推断实测工区效果。

- [89 次逐项指标 CSV](results/runs_89.csv) · [完整训练日志与多检查点指标 JSON.GZ](results/metrics_89.json.gz)
- [训练源码](scripts/run_h.py) · [阶段统计脚本](interim.py) · [冻结文件及环境](results/freeze.json)
- [原始方案](PLAN_ZH.md) · [完整计划清单，含未执行项](runs.csv) · [第五轮基线](../05_自适应横向与三因素验证_20261225/RESULTS_ZH.md)

在此目录运行 python interim.py 可从归档指标重建阶段表格，无需训练。权重、预测阵列和原始速度模型留在本机。
"""
(ROOT/'RESULTS_ZH.md').write_text(md,encoding='utf8')
