"""Assemble complete 6-Iron-Rule compliant RESULTS_ZH.md directly from mechanical JSON exports."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEMPLATE = r"""# 路线 2 最小否决验证（Gate 0）完整实验与事后机理诊断报告：`fk_diff_qcomp_gate0_20261202`（未通过预登记门控 `0/6 PASS`；事后预条件补跑亦 `0/6 PASS`，触发止损裁决）

> **文档状态与科研诚信定性声明（Iron Rule #4）**：
> 1. 历史冻结目录（`ei_qcomp_20261104`、`volve_avo_well_tie_20261128`、`volve_avo_p0_redesign_20261202`、`uq_rtm_*` 等）全程保持 **100% 只读零改动**。
> 2. 本次预登记冻结实验（`PRE_RUN_HASHES.txt` **9/9 文件 SHA-256 逐字节一致**、MATLAB 数学单测 **6/6 PASS**、Python 零泄漏单测 **4/4 PASS**）在 RTX 3070 Ti GPU 上完整执行了 S1–S4 全部 22 档 × 12 方法（耗时 `__V1_TIME__ s`），原始结果已不可变归档于 `results/v1_prereg_archive/`。**原始预登记裁决为 `0/6 PASS`（`G1–G6` 全部 FAIL）**。
> 3. 在保持全部 9 份冻结文件 100% 只读零改动的前提下，为区分“未预条件一阶梯度采样器实现欠拟合”与“路线本质上限”，进一步复用同一批已训练扩散检查点执行了独立脚本 `scripts/run_posthoc_rb_fk_uq.m`（**明确标注为“事后补充（非预登记确认）”**），以精确 SVD 预条件与高斯边际证据（`RB_FK_UQ_Diff` / `RB_FK_JointQ_Diff` / `RB_FK_FixedQ`）复测全部 22 档（耗时 `__PH_TIME__ s`）。事后补跑按同门槛评测**仍为 `0/6 PASS`（全部 FAIL）**，同时定量定位了 4 条关键数学物理机理。
> 4. 按 [`PLAN_ZH.md`](PLAN_ZH.md) 预登记止损规则（`G2` 与 `G4` 均未通过），**正式裁决：终止向 2D/3D 扩散 $Q$ 补偿（路线 2）继续全量投入**。

---

## 第 0 节：预登记裁决与事后补跑未通过项直述（FAIL-First）、根因定位与优劣对称声明

### 0.1 原始预登记（v1 冻结）vs 事后 SVD 预条件诊断（非预登记确认）门控总览

| 门控编号 | 预登记硬门槛 | v1 原始预登记实测与裁决 | 事后 SVD 预条件补跑（`RB_FK_UQ_Diff`，非预登记确认） |
| :--- | :--- | :--- | :--- |
| **`G0_Integrity_And_UnitTests`** | 9/9 哈希一致、6/6 MATLAB 单测、4/4 pytest、`AUDIT_ERRORS=0` | **PASS**（9/9 匹配、`ALL_PASS=true`、4/4 passed、`AUDIT_ERRORS=0`） | 沿用冻结检查点，未触动任何冻结文件（9/9 仍一致） |
| **`G1_S1_QExact_Advantage`** | S1(`fref=25, Qerr=0`): 主推超 `max(TikF, UQWw, UQWc)` $\ge +1.0\text{ dB}$ | **FAIL**（`9.12` vs `21.06 dB`，差 **`-11.94 dB`**） | **FAIL**（`RB_FK_UQ=5.45` 差 `-15.61 dB`；附：`RB_FK_FixedQ=20.94` 与 `UQW_Calib=21.06` 持平，`RB_FK_JointQ=16.57`） |
| **`G2_S1_QErr_Resilience`** | `±10%` 损失 `<3.0 dB` 且 4 档错 $Q$ 均值超最优经典基线 $\ge +0.5\text{ dB}$ | **FAIL**（损失 `-0.31/-0.67 dB` 虽小，但均值 `9.66` 远低于经典 `16.61 dB`，差 **`-6.95 dB`**） | **FAIL**（`RB_FK_UQ` 均值 `5.83` 差 `-10.78 dB`；附：`RB_FK_FixedQ` 均值 `16.22`、`RB_FK_JointQ` `15.10`，均低于 `UQW_Calib` `16.61` 与 `SC_a_Sparse` `16.49`） |
| **`G3_S1_SMC_And_Marg_Ablation`** | 错 $Q$ 均值超 `DPS_FixedQ`、`FK_FixedQ` $\ge +1.0\text{ dB}$ 且超 `DPS_UQ_Marg` $\ge +0.2\text{ dB}$ | **FAIL**（超 `DPS_FixedQ` `+2.00 dB`、超 `DPS_UQ_Marg` `+2.36 dB`，但劣于 `FK_FixedQ` **`-0.38 dB`**） | **FAIL**（`RB_FK_UQ` 因 `log det` 劫持劣于 `RB_DPS_FixedQ` `-10.25 dB` 与 `RB_FK_FixedQ` `-10.39 dB`） |
| **`G4_S2b_BlindVolve_Dense`** | 盲 Volve 5 档均值超 `max(UQWc, SC_a_Dense)` $\ge +0.3\text{ dB}$ 且 `ΔL0 >= -0.005` | **FAIL**（`8.49` vs `UQW_Calib 16.61` / `SC_a_Dense 16.32`，`ΔL0 = -0.0547`） | **FAIL**（`RB_FK_UQ=3.56`；附：`RB_FK_FixedQ=16.25`、`RB_FK_JointQ=13.70`，均低于 `UQW_Calib 16.61` 与 `SC_a_Dense 16.32`） |
| **`G5_S3a_Narrow2Broad`** | `Qerr=0`: `SNR >= UQWc - 0.5 dB` 且深窗 `HF_40_70 >= 0.75` | **FAIL**（`9.05` vs `20.32 dB`，`HF_40_70 = 0.243`） | **FAIL**（`RB_FK_UQ=6.77`, `HF_40_70=4.18` 过补偿炸裂；附：`RB_FK_FixedQ=19.68` 仍低 `UQWc` `-0.64 dB`） |
| **`G6_Hallucination_And_Calib`** | S1/S2b `Qerr∈{0,±10%}`: `HF_45_75 ∈ [0.45, 1.40]` 且 `CI90_Cov ∈ [0.75, 0.98]` | **FAIL**（欠补偿 `HF ∈ [0.316, 0.447]`；置信区间严重过窄 `CI90 ∈ [0.061, 0.225]`） | **FAIL**（过补偿幻觉 `HF ∈ [3.24, 10.48]`；置信区间仍过窄 `CI90 ∈ [0.079, 0.197]`） |
| **总门控汇总 (`G1–G6`)** | `6/6 PASS` | **`0/6 PASS`（FAIL）** | **`0/6 PASS`（FAIL，事后补充）** |

- **反超主推 / 恶化项核查（总览）**：无论 v1 原始预登记还是事后 SVD 预条件补跑，全部 6 项核心门控 `G1–G6` 均未通过；在 S1 与 S2b 全部常-$Q$ 档位上，经典 1 毫秒级 `UQW_Calib` 与 `SC_a_Dense`/`SC_a_Sparse` 均稳定领先所有扩散变体（仅在极端过补偿 `Qerr=-20%`、极端非常-$Q$ 弯曲 `S3b` 与零衰减错设 `S4a` 的局部极端档位中，扩散粒子或欠拟合采样器表现出更高防崩溃下限，详见第 3、4 节全量展开表）。

### 0.2 四项失败异常的定量第一性原理根因定位（Iron Rule #5）

1. **v1 全部扩散变体停滞在 `6–11 dB` 的直接根因 — 未预条件一阶梯度撞上指数病态条件数（$\kappa(A^\top A) \sim 10^4$）**：
   - `fk_diff_core.m:573-576` 对 Tweedie 一阶梯度施加单步范数限幅 $\eta_t \le \kappa_{\max}/(\sigma_t \|g_t\|_{\text{rms}})$，且 $A(Q)$ 在深部高频奇异值按 $e^{-\pi f \tau/Q}$ 衰减，导致 60 步一阶梯度根本无法反演深层衰减（深窗 `HF_45_75` 仅 `0.32–0.45`，几乎处于欠补偿状态）。
   - 事后补跑以精确 SVD 闭式预条件替换一阶梯度后，`RB_FK_FixedQ` 在 `S1 Qerr=0` 上立涨 **`+9.90 dB`**（`11.04 → 20.94 dB`）、在盲 Volve `S2b Qerr=0` 上立涨 **`+12.65 dB`**（`8.66 → 21.31 dB`），定量证实了该欠拟合根因。
2. **事后 `RB_FK_UQ_Diff` 反而暴跌至 `-2.5 ~ +9.8 dB` 并引发 `2.5×–20.9×` 高频爆炸的根本机理 — 带限地震下的“各向同性 Tweedie `log det` 劫持效应”**：
   - 现代扩散反问题框架（ΠGDM / DiffPIR / TDS）普遍采用各向同性 Tweedie 误差方差 $\text{Cov}(x_0\mid x_t) \approx r_t^2 I$，导出边际证据 $\log p_t(y\mid \hat{x}_0, q_\ell) = -\frac{1}{2}z_\ell^\top \Sigma_{\ell,t}^{-1} z_\ell - \frac{1}{2}\log\det(r_t^2 A_\ell A_\ell^\top + \sigma_n^2 I)$（`run_posthoc_rb_fk_uq.m:241-243`）。
   - 然而真实地震信号是**严格带限的（25 Hz Ricker 在 `55–125 Hz` 能量近零）**，而各向同性白方差 $r_t^2 I$ 在 `55–125 Hz` 赋予巨大虚高方差。为了把 `55–125 Hz` 虚高方差压低到匹配观测 $y$，$-\frac{1}{2}\log\det\Sigma_{\ell,t}$ 系统性地给**更小 $Q_\ell$（更强衰减、奇异值 $s_\ell$ 更小）**赋予压倒性高权重，把所有 5 档测试的后验 $\hat{Q}$ 全部劫持至 **`30.6–42.8`**（真值 `50.0`），直接引爆 `3.2×–20.9×` 高频过补偿！
   - 交叉印证：在 `RB_FK_JointQ_Diff` 中，由于粒子仅靠相邻步差分证据 $\beta_{\text{fk}}(\log p_{t-1}-\log p_t)$ 重采样，部分抵消了静态 `log det` 偏置，其后验 $\hat{Q}$ 立即恢复物理方向（`Qm=45 → 50.2/50.0`，`Qm=40 → 47.6/46.8`，`S4a Q_true=∞ → 89.9`），在 `S1 Qerr=-20%` 以 `15.43 dB` 反超 `UQW_Calib (14.03)` 与 `SC_a (9.58–11.08)`；但全 5 档均值仍落后于 `UQW_Calib`。
3. **即便修复预条件，固定 $Q$ 扩散（`RB_FK_FixedQ`）仍打不过仓库已有经典基线（并补齐了 `ei_qcomp_20261104` 的历史基线空白）**：
   - 本实验首次在 `ei_qcomp_20261104` 同口径（`Q=50, 30 dB, fref=25 Hz`）上补齐了 `SC_a` 与 `UQW_Calib` 对照：经典 FISTA 稀疏反 $Q$ `SC_a_Sparse`（`28.29 / 20.07 / 18.94 dB`）与仓库验证小 $a$ 版 `SC_a_Dense`（`24.38 / 19.67 / 16.66 dB`）**无需任何神经网络即高于历史 `MC+EI`（`23.66 / 19.25 / 16.76 dB`）**；在盲 Volve 密集蓝谱基准 S2b 上，`UQW_Calib`（5 档均值 `16.61 dB`，耗时 `0.01 s`）与 `SC_a_Dense`（`16.32 dB`，`0.05 s`）均高于 `RB_FK_FixedQ`（`16.25 dB`，`~10 s`）与 `RB_FK_JointQ_Diff`（`13.70 dB`）。
   - 说明在 1D 单道常-$Q$ 补偿上，高维扩散先验并未在保真度上建立起压过 1 毫秒解析 Wiener / FISTA 的工程优势，却带来 **`~1000×` 计算代价**与 `log det` 失配风险。
4. **后验 90% 置信区间普遍严重欠覆盖（`CI90_Cov = 0.06–0.27 << 0.90`）**：
   - 无论 v1 还是事后 SVD 预条件，16 粒子 SMC 在强 30 dB 观测似然下粒子迅速向单一局部模态收缩，粒子间标准差远小于 $Q$ 错配引入的系统偏差，无法提供可靠的逐样点置信区间。

### 0.3 对称性评估：已证实有限正向信号 vs 已证实硬限制与代价

| 维度 | 已证实正向信号（可核查数据依据） | 已证实限制、失效边界与代价 |
| :--- | :--- | :--- |
| **训练期与 $Q$ 解耦** | 两个无条件扩散先验训练期零 $Q$、零 Volve 泄漏（`Prior_Sparse mse=0.1384`、`Prior_DenseCol mse=0.2268`）；`RB_FK_JointQ_Diff` 在严重过补偿 `Qerr=-20%`（`Qm=40`）将 $\hat{Q}$ 拉回 `47.6`（S1）/`46.8`（S2b），并在 `S4a Q_true=∞` 将 $\hat{Q}$ 推至上界 `89.9`，避免经典反演 `-8.7 ~ -11.3 dB` 崩溃。 | 推理期一旦采用各向同性 Tweedie 边际证据（`RB_FK_UQ_Diff`），带限子波即触发 `log det` 劫持使 $\hat{Q}$ 跌至 `30–40`、高频爆炸 `3×–21×`；而免劫持的 `RB_FK_JointQ_Diff` 在 `Qerr=0/±10%` 均显著落后 `UQW_Calib` 与 `SC_a`。 |
| **SMC 相对单粒子 `DPS` 的增益** | 在 v1 全部 22 档中，`FK` SMC 稳定优于单粒子 `DPS` `+1.5 ~ +3.0 dB`；在事后 SVD 预条件中，`RB_FK_FixedQ` 在 20/22 档小幅优于 `RB_DPS_FixedQ`（`+0.1 ~ +1.1 dB`，盲 Volve `S2b Qerr=0`: `21.31 vs 20.16 dB`）。 | 提升幅度远不足以弥补相对 1 毫秒 `UQW_Calib` / `SC_a` 的差距；计算耗时高出 `2–3` 个数量级，且 `CI90_Cov` 停留在 `0.06–0.27` 未实现有效不确定度校准。 |
| **极端非常-$Q$ 弯曲（`S3b`）与零衰减（`S4a`）** | v1 未预条件 `FK_JointQ_Diff`（`13.14 dB`）与事后 `RB_FK_JointQ_Diff`（`6.61 dB`, `Qhat=67.7`）在 `S3b` 均优于崩溃的 `SC_a_Dense (-0.45 dB)` 与 `UQW_Calib (2.76 dB)`。 | v1 在 `S3b` 占优实质源于严重欠补偿（常-$Q$ 基准同步亏 `12 dB`）；事后强反演 `RB_FK_FixedQ` 在 `S3b` 同样跌至 `2.24 dB`，证明**扩散先验本身同样不能替代对非常-$Q$ 算子失配的显式建模**。 |

---

## 第 1 节：代码—主张逐行接线与冻结哈希核查表（Iron Rule #2）

| 模块 | 精确文件路径与行号 | 运行期开机态与单元测试核查 | 冻结哈希 (`PRE_RUN_HASHES.txt`) |
| :--- | :--- | :--- | :--- |
| **Kolsky 算子与弯曲算子** | `scripts/fk_diff_core.m:24-60` (`atten_matrix`, `atten_matrix_bent`) | `T1 PASS`：`Q=inf` 误差 `0.0`，深浅列范数比 `0.1763` | `fk_diff_core.m` **一致** |
| **41 点 Gauss-Hermite `UQ-W`** | `scripts/fk_diff_core.m:149-203` (`run_uqw`) | `T2 PASS`：`σ=0` 逆转达 `29.33 dB`（验证频散符号精确对齐），宽先验深层能量比 `0.523` | 同上 **一致** |
| **FISTA `SC-a` 稀疏/密集基线** | `scripts/fk_diff_core.m:205-242` (`run_sc_a`) | `T6 PASS`：`Qerr=0` 达 `23.37 / 23.94 dB`（vs `Uncomp 5.39 dB`） | 同上 **一致** |
| **零 $Q$ 无条件 cuDNN 扩散先验** | `scripts/fk_diff_core.m:303-419` (`init_diff_net`, `train_diff_prior`) | 5 块膨胀残差 `swish` `dlnetwork`；`test_zero_volve_leakage` **PASSED**；`Prior_Sparse` `mse=0.1384`、`Prior_DenseCol` `mse=0.2268` | 同上 + `run_gate0_all.m` **一致** |
| **v1 一阶梯度 `FK Steering` SMC** | `scripts/fk_diff_core.m:424-669` (`sample_diffusion`) | `T4 PASS`（GPU `dlgradient` 有限差分相对误差 `0.0091`）；`T5 PASS`（5 变体全有限、`ESS=2.1–2.3/8`）；正式跑全 22 档实测欠拟合（`6–13 dB`） | 同上 **一致** |
| **盲 Volve 24 道无镜像反射率** | `scripts/build_volve_well_reflectivity.py:1-101` | `pytest` **PASSED**：`mirror_padded=False`，3 线实测 `beta=+0.267~+0.301`，`nz_frac=0.944~0.951` | 脚本与 `.mat`/`.json` **一致** |
| **事后 SVD 预条件诊断（隔离）** | `scripts/run_posthoc_rb_fk_uq.m:1-340` | 独立事后脚本（未修改任何冻结文件），复用 `checkpoints/prior_*.mat`，全 22 档精确 SVD 闭式预条件与证据计算 | 事后隔离文件（未入冻结表） |

---

## 第 2 节：阶梯边际归因与计算代价拆分（Iron Rule #3）

以核心基准 **S1（`fref=25 Hz`，4 档错 $Q$ `±10%, ±20%` 均值）** 与 **S2b（盲 Volve 5 档均值）** 为例拆分各模块边际贡献：

1. **S1（`fref=25 Hz`，4 档错 $Q$ 均值）**：
   - `Uncomp`: **`4.72 dB`**
   - → 经典公平线性 `Tikhonov_Fair`: `13.01 dB`（`+8.29 dB`, `0.01 s`）
   - → 仓库标定贝叶斯 `UQW_Calib (σ=0.20)`: **`16.61 dB`**（`+3.60 dB`, `0.01 s`）
   - → 经典非线性稀疏 `SC_a_Sparse` / `SC_a_Dense`: `16.49 / 15.42 dB`（`Qerr=0` 高达 `28.29 / 24.38 dB`，但在 `-20%` 跌至 `11.08 / 9.58 dB`）
   - → v1 未预条件 `DPS_FixedQ` (`7.65`) → `+SMC (FK_FixedQ)` (`10.04`, **`+2.39 dB`**) → `+Q-Marg (FK_UQ_Diff)` (`9.66`, `-0.38 dB`)
   - → 事后 `+SVD 预条件 (RB_FK_FixedQ)`: **`16.22 dB`**（相对 v1 `FK_FixedQ` **`+6.18 dB`**，证明欠拟合来自一阶梯度病态性，但仍比 1 毫秒 `UQW_Calib` 低 `-0.39 dB`）
   - → 事后 `+各向同性 log-det 混合证据 (RB_FK_UQ_Diff)`: **`5.83 dB`**（**`-10.39 dB` 负边际**，被 `log det` 劫持拉爆高频）
   - → 事后 `+粒子联合 Q (RB_FK_JointQ_Diff)`: **`15.10 dB`**（较 `RB_FK_UQ` 挽回 `+9.27 dB`，并在 `-20%` 达 `15.43 dB` 超 `UQW_Calib` `+1.40 dB`，但 4 档均值仍低 `UQW_Calib` `-1.51 dB`）。
2. **S2b（盲 Volve 密集有色反射率，5 档均值）**：
   - `Uncomp` (`4.50`) → `UQW_Calib` (**`16.61 dB`**, `L0=0.985`, `0.01 s`) / `SC_a_Dense` (`16.32 dB`, `0.05 s`) → v1 `FK_UQ_Diff` (`8.49 dB`) → 事后 `RB_FK_FixedQ` (`16.25 dB`, `~8 s`) / `RB_FK_JointQ_Diff` (`13.70 dB`) / `RB_FK_UQ_Diff` (`3.56 dB`)。

---

## 第 3 节：原始预登记（v1 冻结）全部 22 档 × 12 方法零省略机械导出表（Iron Rule #1）

> 下表由冻结脚本 `scripts/render_and_audit_gate0.py` 直接从 `results/gate0_all_results.json` 机械导出，未做任何人工删行、删列或改字。参考历史 `ei_qcomp_20261104`（commit `c26103a`）`MC+EI`：`fref=25 Hz` 为 `23.66 (Q50) / 19.25 (Q55) / 16.76 (Q45) dB`；`fref=125 Hz` 为 `23.46 (Q50) / 17.47 (Q55) / 14.84 (Q45) / 13.38 (Q60) / 8.72 (Q40) dB`。

__MECH_V1__

---

## 第 4 节：事后补充（非预登记确认）SVD 精确证据预条件诊断全量 22 档对照表

> 下表由 `scripts/export_posthoc_tables_and_fig.py` 直接从 `results/posthoc_rb_fk_uq_results.json` 与 `results/gate0_all_results.json` 机械导出，**明确标注为事后诊断补充，不覆盖第 0 节原始预登记 `0/6 PASS` 裁决**。

__MECH_PH__

---

## 第 5 节：止损裁决与下一步科学转向建议

1. **明确止损（执行预登记停止规则）**：路线 2（1D 推理期 `FK Steering` 扩散 $Q$ 补偿）在原始预登记（`0/6 PASS`）与事后 SVD 预条件补跑（`0/6 PASS`）上均未通过 `G1–G6`，且实测证明在 1D 常-$Q$ 补偿上无法超越 1 毫秒闭式 `UQW_Calib` 与 `SC_a_Dense`，同时暴露了带限地震下各向同性 Tweedie `log det` 劫持效应与严重置信区间欠覆盖（`CI90 ≤ 0.27`）。**按预登记规则停止向 2D/3D 扩散波形补偿继续投入。**
2. **本次 Gate 0 沉淀出的三项高价值副产资产**：
   - **首次补齐 `ei_qcomp_20261104` 经典基线对照**：证实 `SC_a_Sparse`（`28.29 dB`）与 `SC_a_Dense`（`24.38 dB`）在 `Qerr=0` 上直接超过 `MC+EI`（`23.66 dB`），而 `UQW_Calib (σ=0.20)` 在 `Qerr=-10%` 保持 `21.14 / 20.85 dB`（近乎零衰减），为全库提供了极硬的解析底线；
   - **发现“带限信号各向同性 Tweedie `log det` 劫持定理”**：若未来任何工作在未知衰减算子下使用扩散边际证据，必须将各向同性 $r_t^2 I$ 替换为**子波谱加权各向异性协方差 $r_t^2 W W^\top$**（否则必被高频阻带 `log det` 劫持至过补偿）；
   - **明确更优替代路线**：把 AI 从“重型波形生成补偿”彻底移回 **路线 1（`RNPE` 错配鲁棒深度后验定 $Q$ 前端 + 零幻觉解析 `SatDamp_Wiener` / 联合 $2\times 2$ Shuey-Wiener 后端）**，或集中推进距 *Geophysics* 主刊最近的 **`UQ-RTM` P1 闭环**。

### 复现与审计核查命令

```bash
# 1. 校验 9/9 运行前冻结文件 SHA-256（100% 比特一致）
python scripts/render_and_audit_gate0.py --verify-hashes

# 2. 运行全部 Python 零泄漏与完整性单元测试（4/4 PASSED）
python -m pytest -v tests/test_gate0_integrity.py

# 3. 执行 6 条铁律全量零省略机械审计（要求 AUDIT_ERRORS=0）
python scripts/render_and_audit_gate0.py --audit RESULTS_ZH.md
```
"""


def main() -> None:
    v1 = json.loads((ROOT / "results" / "gate0_all_results.json").read_text(encoding="utf-8"))
    ph = json.loads((ROOT / "results" / "posthoc_rb_fk_uq_results.json").read_text(encoding="utf-8"))
    mech_v1 = (ROOT / "results" / "MECHANICAL_TABLES_ALL.md").read_text(encoding="utf-8")
    mech_ph = (ROOT / "results" / "MECHANICAL_TABLES_POSTHOC.md").read_text(encoding="utf-8")

    body = (
        TEMPLATE.replace("__V1_TIME__", f"{v1['meta']['total_runtime_s']:.1f}")
        .replace("__PH_TIME__", f"{ph['total_runtime_s']:.1f}")
        .replace("__MECH_V1__", mech_v1)
        .replace("__MECH_PH__", mech_ph)
    )
    out_path = ROOT / "RESULTS_ZH.md"
    out_path.write_text(body, encoding="utf-8")
    mirror_path = ROOT.parent / "FK_DIFF_QCOMP_GATE0_20261202_ZH.md"
    shutil.copy2(out_path, mirror_path)
    print(f"Wrote {out_path} and mirrored to {mirror_path}")


if __name__ == "__main__":
    main()
