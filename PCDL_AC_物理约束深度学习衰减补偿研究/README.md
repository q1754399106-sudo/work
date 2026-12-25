# PCDL-AC 物理约束深度学习地震衰减补偿专题研究（2026-12-24 至 2026-12-25）

本专题目录系统整理了基于 **Gao et al. (2025, *IEEE TGRS*, Vol. 63, Art. 4502415)**《Physics-Constrained Deep Learning for Attenuation Compensation of Nonstationary Seismic Data》展开的**连续五轮隔离实验、全部完整源码、单元测试、冻结 SHA-256 哈希、原始 JSON、出版级图件（含地震剖面/残差/权重可视化）、UTF-8 日志及红队独立审计报告**。

> **科研诚信声明**：全部五轮实验严格遵循预登记冻结门控、全量零省略汇报、反超/恶化项单列核查与自动化完整性审计（均以 `AUDIT_ERRORS = 0` 通过）。所有失败门控、参数定标缺陷、假设证伪与实测边界均原样留档，严禁美化。

---

## 一、五轮研究演进总览（含全部失败项与核心发现）

| 轮次与目录 | 核心目标 | 预登记门控裁决 | 核心证实结论与暴露的硬伤 / 边界 | 入口报告 |
|---|---|---|---|---|
| **[01_v1_复现与横向初探_20261224/](01_v1_复现与横向初探_20261224/)** | 复现原文 1D LSTM 并初探 4 级 2D 横向耦合 | **2/7 PASS**（G0/G4 通过；G1/G2/G3/G5/G6 FAIL；AUDIT=0） | 红队反审戳破权重不对等假象：给 1D 经典 `ACI` 补上同款深浅权重 `T` 后反超 v1 神经 2D；暴露 `GroupNorm` 切片偏移与实测带外泄漏（16–136×）。 | [v1 报告](01_v1_复现与横向初探_20261224/RESULTS_ZH.md) |
| **[02_v2_架构修复与止损_20261224/](02_v2_架构修复与止损_20261224/)** | 同 `T`-权公平对决、`DipWarpNet` 与 3 点 UQ | **3/7 PASS**（V0/V1/V4 通过；V2/V3/V5/V6 FAIL 触发止损；AUDIT=0） | 实锤逐像素 `ChannelLayerNorm` 抹平地震深浅振幅包络导致欠收敛；事后去 LN 恢复至 12.20/8.08 dB 但 2D 仍在 15 dB 输给 1D。 | [v2 报告](02_v2_架构修复与止损_20261224/RESULTS_ZH.md) |
| **[03_4x4时间横向选拔_20261224/](03_4x4时间横向选拔_20261224/)** | 4 时间主干 × 4 横向模块 = 16 组合两阶段锦标赛 | **5/7 PASS**（C0/C1/C2/C5/C6 通过；C3/C4 FAIL；AUDIT=0） | 物理展开 HQS-Proximal 骨干 `T4_UnrolledProx` 包揽前 4，3 种子 >10σ 击败同 `T` 权经典及 Oracle；暴露 Volve 未设 `58 Hz` 上限的定标失误（C4 FAIL）。 | [v3 报告](03_4x4时间横向选拔_20261224/RESULTS_ZH.md) |
| **[04_大规模五套件旗舰验证_20261225/](04_大规模五套件旗舰验证_20261225/)** | 15 格×3 种子相图 + Volve 10 井 + 物理失配/零逆犯罪 + 零样本 + 消融 | **3/7 PASS**（L0/L2/L5 通过；**L1/L3/L4/L6 FAIL**；**L7 AUDIT=0**） | ① **Suite A（15 格×3 种子）**：`15/15` 胜 `ACI2D_Unsup`、`12/15` 胜 `Oracle`、`15/15` 胜 `T1_LSTM`，但 `Q=25, 0 dB` 下 `T4_X1_lat` 出现 `+1.33 ms` 倾角微漂致 `L1 FAIL`（纯 1D `T4_X0_1D` 15/15 均 `0.0 ms`）；② **Suite B（Volve 10 井）**：`f_max<=58 Hz` 彻底锁死 OOB（`0.09–0.65×`），9/10 井显著胜 `Uncomp`（`+0.184, p=0.0022`）并胜 `T1_LSTM`，但与强经典 `ACI2D` 统计持平（`Δ=-0.0008~+0.0053`），难井 `F-14` 全员退化；③ **Suite C**：GSLS 22.9% 零逆犯罪仍胜 `Oracle`（`7.01 vs 6.83`），但 Volve 半合成真噪落后 `ACI2D` `-0.48 dB`（`L4 FAIL`）、`-20% Q` 下 `SafeRho` 补丁证伪（`+0.01 dB`，`L3 FAIL`）、有色噪声 MAD 低估致输给 `ACS`；④ **Suite D**：跨剖面零微调泛化落差 `<0.45 dB`，显存较原论文 LSTM（9,343 MB）省 **22–24 倍**（`378–418 MB`）；⑤ **Suite E**：1D 极稀疏 5 脉冲 `15 dB` (`Q=400..50`) 被 `T1_LSTM` 反超（`L6 FAIL`）；⑥ **红队核心归因纠偏**：`lam_lat=0` 时 `X3_LocalAttn` 近休眠，85%–100% 基础增益来自 7k 参数纯 1D `T4_X0_1D`，横向增益需 `lam_lat>0` 激活。 | [v4 旗舰报告](04_大规模五套件旗舰验证_20261225/RESULTS_ZH.md) |
| **[05_自适应横向与三因素验证_20261225/](05_自适应横向与三因素验证_20261225/)** | 主方案 Batch F0（自适应权 `A1` vs `B1/R1`）+ 补充方案 Batch G0（`A/B/C` 2×2×2 析因，48 条） | **F0/G0 筛查过线（`M3/M5`）；GPU `≤0.01 dB` 回归与因素 B FAIL；AUDIT=0**（`F1–F4, G1–G3` 未验证） | ① **因素 C（`M3`, 逐层显式解析伴随，零新增参数）**是唯一两档噪声边际主效应均为正的因素，`5 dB` 盲道/复杂区/缓层/高频保真均列 8 组第一（`10.044/10.162/10.780 dB`，`+0.097/+0.134/+0.036 vs M0`），`15 dB` 与 `M0` 持平且缓层最优，但 `5 dB` 仍有 `1/3` 种子反转且 `ep50` 与 `M0` 持平；② **因素 B（多频带 `0.5/1.0/1.5` + `κ` 配平）全线证伪**（主效应 `-1.78 / -1.60 dB`，高频 RMS 比塌至 `0.27–0.41` 且跌破纯 1D `T4_X0_1D`）；③ **因素 A（`A1/M1`）双刃暴露**：`15 dB` 复杂区微正 `+0.071 dB` 但 `lagP95` 增至 `1.0 ms`，`5 dB` 全项退化且败给错位 `R1`（块配平放大 `1.449×` 损害缓层）；④ **CUDA 确定性缺陷**：`reflection_pad2d_backward_cuda` 导致 GPU 端到端回归差 `0.011–0.168 dB`（CPU 单测 `<1e-6`）；⑤ 附 `5 dB` 与 `15 dB` 全剖面/复杂区放大/残差/`b,S,P,w` 权重与单道波形对比图。 | [v5 F0+G0 报告](05_自适应横向与三因素验证_20261225/RESULTS_ZH.md) |

---

## 二、快速代码审阅导航（聚焦最新旗舰版 `04_大规模五套件旗舰验证_20261225/`）

- **交互式网络架构图**：[架构图/pcdl_network_architectures.html](架构图/pcdl_network_architectures.html)（下载后浏览器打开可交互查看原文 LSTM 与 `T4_UnrolledProx × X0/X1/X2/X3` 完整数据流）
- **核心算法源码（6 个核心模块）**：
  - [scripts/physics_ops.py](04_大规模五套件旗舰验证_20261225/scripts/physics_ops.py)：Wang 幂律 `L_Q`、独立三机制 GSLS 因果黏弹性正演 `L_GSLS`、有色非高斯+45° 混合相位构造、结构张量倾角
  - [scripts/baselines.py](04_大规模五套件旗舰验证_20261225/scripts/baselines.py)：全 `T`-权公平经典基线（`ACS`、`ACI_1D_Tw`、`ACI_2D_Dip_Tw_Unsup/Oracle`，支持常 Q 与分块变 Q `L_blocks`）
  - [scripts/models.py](04_大规模五套件旗舰验证_20261225/scripts/models.py)：`T1_OrigLSTM`、`T4UnrolledProxCombo`（可配级数 `K` 与 `SafeRho` 下界）、向量化 `LateralLocalAttnPreserveV (X3)`、`LateralCNNNoLN (X1)` 及倾角横向/带外零空间损失
  - [scripts/trainers.py](04_大规模五套件旗舰验证_20261225/scripts/trainers.py)：确定性 GPU 训练器、Morozov 偏差屏障早停、0 步零样本推理 `infer_zero_shot`、2-Fold 跨井 SS 训练器 `train_multiwell_ss_model` 及显存/延迟基准
  - [scripts/datasets.py](04_大规模五套件旗舰验证_20261225/scripts/datasets.py)：Marmousi-II 参数化与左右零重叠切分、Volve 全部 10 口实测斜井曲折任意测线幕帘提取、官方 Volve 半合成零逆犯罪构造、1D 稀疏五层基准
  - [scripts/metrics.py](04_大规模五套件旗舰验证_20261225/scripts/metrics.py)：零省略评价指标（`L0`/`max_r`/`lag_ms`/`OOB`/谱质心与斜率）及配对 `t` 检验 / Wilcoxon / Bootstrap 置信区间
- **五大实验套件运行脚本**：
  - [run_suite_a_phase_3seed.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_a_phase_3seed.py) · [run_suite_b_volve10.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_b_volve10.py) · [run_suite_c_stress_zic.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_c_stress_zic.py) · [run_suite_d_generalization.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_d_generalization.py) · [run_suite_e_ablations.py](04_大规模五套件旗舰验证_20261225/scripts/run_suite_e_ablations.py)
- **单元测试、冻结哈希与自动化完整性审计**：
  - [tests/test_large_scale_integrity.py](04_大规模五套件旗舰验证_20261225/tests/test_large_scale_integrity.py) · [PRE_RUN_HASHES.json](04_大规模五套件旗舰验证_20261225/PRE_RUN_HASHES.json) · [audit_large_scale_integrity.py](04_大规模五套件旗舰验证_20261225/scripts/audit_large_scale_integrity.py) · [integrity_audit.log](04_大规模五套件旗舰验证_20261225/logs/integrity_audit.log)
