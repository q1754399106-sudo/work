# M6 预测 Q 驱动地震衰减补偿
请先看 [核心实验、未通过项和下一阶段决策](reports/核心实验与下一阶段_ZH.md) 以及 [开发全指标](reports/dev_all_metrics.md)。以下为前期 [阶段报告](RESULTS_ZH.md)、[全表](reports/pilot_tables.md)、[审计](reports/AUDIT_ZH.md)、[检索](LITERATURE_REVIEW_ZH.md)、[推导](THEORY_ZH.md)、[预设](PLAN_ZH.md)。目录完全独立。original 是上游基线脚本及文档，m5_config.py 只处理模块搜索路径。原批处理的外部输入没有随包分发。

## 运行
在本目录执行。推荐 Python 3.12、NVIDIA CUDA 12.4 对应的 torch 2.6。实际环境见 logs/env.txt。Linux 建议安装 Arial 与 Microsoft YaHei 或同名授权字体。用干净的 results 和 checkpoints 目录复跑，已有完成日志与权重会被复用。同名未完成模型从头重训。训练前必须通过 CUDA 测试。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python scripts/cloud.py pilot
python scripts/cloud.py dev
python scripts/cloud.py confirm
```

cloud.py 先验收再生成数据。默认 M6_DATA=data，可独立生成原分布训练及验证。dev 默认核心四组。Linux 用 M6_ALL=1 M6_ARCH=M2,M4,M5-G,M5-L python scripts/cloud.py dev 扩到全矩阵。M6_CHUNK 默认128，显存不足可设32。confirm 只在开发 M4_full 通过时生成新样本并运行四组。若仅 M2 通过，需要单独冻结 M2 确认研究。禁止将 pilot_gate 当开发筛选。模型蒸馏、调参、重新择种子均未做。云端脚本的组成模块已在本机运行，云端整链未实测。

本机复测使用 D:/pcdl6/env/Scripts/python.exe 与 D:/M53_run27 内 train.npz、val.npz。命令为 python tests/check.py，python tests/routes.py，python scripts/train.py pilot D:/M53_run27 base，随后依次用 k1,k3,k5,full,stop,wave,joint,w01,w10,film,noTS,noB 作为最后一个参数。数据由 python scripts/data.py data pilot=6 dev=60 legacy=30 extra 生成。python scripts/aci.py data pilot 输出 JSON 行，存 results/aci.jsonl。python scripts/eval.py data pilot pilot extra field 导出逐张指标，未配置 VOLVE 时省略 field。python scripts/budget.py D:/M53_run27 data，python scripts/mechanism.py pilot data，python scripts/transfer.py pilot。最后按顺序运行 scripts/stats.py pilot、scripts/tables.py pilot、scripts/plots.py pilot data。各命令均使用 python。日志 base、arms、budget、dev 分组保存。开发采用 M6_ARCH=M2,M4，22轮。监看 logs/dev.log。仅复现旧 T1 时指定 legacy，原始报告不用于选择。

## 额外数据
把包含 vp_12p5、dx_m 的 marmousi2_vp_12p5m_full.mat 和 [Viking 速度文件](https://sweepx.deepwave.group/tasks/datasets/viking/) 放在数据目录。Viking 源自 shaowinw/seismic-benchmark-models 的 viking_graben_line12/derived/viking_initial_vp_12.5m.npy，镜像下载后核对 SHA-256 ffaa4bb07d9a91fe475e4ecee5232a9b977a1f57d5966e2aaee55e069aa2dea6。未提供时额外集只运行合成部分。VOLVE 环境变量指向含 inputs/posthoc_curtain.mat、analysis/posthoc_references.mat 的 field_vsp_volve_f11_20261026 目录，本机从 D:/C-Drive-Archive/baseline-pre-migration/地震衰减补偿研究 下只读加载，未上传或重新分发。合成集与公开模型另见发布附件。

## 读表
M6-0/1 为 M2/M4 base，2 为 aci，3 为 film，4 为 joint 与 wave，5 为 k1/k3/k5，6 为 full（K3、0.05）与 w01、w10，7 为 stop，8/9/10 为 interventions 的 true、constant、random（只换求解器输入）。noB、noTS 取消局部或累积监督，保留 TV。每个 epoch 的 loss、首批梯度及步长系数存 results/阶段_骨干_分组_种子.json，具体模型权重同名 .pt。summary、regimes、paired、power 和 *Means.csv 均为汇总。辅助带宽 60–95 Hz，OOB 88–122 Hz，绝对时移 P95 每4道取样，SSIM 用7×7均匀窗与逐张真值动态范围。相位取真值谱能量加权圆周绝对误差，噪声增益为同一网络含噪与无噪输出差的 RMS 除输入噪声 RMS。尾部按每种子最差 ceil(10% N) 平均。

## GitHub 归档
从 [M6 Release](https://github.com/q1754399106-sudo/work/releases/tag/m6-physicscoupled-20261227) 下载 18 个附件到同一目录，在项目根运行 python scripts/restore_assets.py 附件目录。清单 config/release.json 同时列出原包与分卷 SHA-256，恢复 108 份完整模型检查点及合成和参考资料。复核用 python scripts/audit_report_integrity.py，重做 M5.6 对照用 python scripts/compare56.py 和 python scripts/within56.py。事后移窗验证方案未进行训练。开发门槛未过，未生成正式确认集。Volve 原始数据不分发。scripts/complete_core.py 是本机队列，云端按上文执行。
