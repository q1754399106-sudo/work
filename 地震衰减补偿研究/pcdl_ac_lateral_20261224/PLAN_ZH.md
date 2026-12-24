# PCDL-AC 论文复现与横向信息融合研究预登记实验方案（PLAN_ZH）

- **实验编号**：`pcdl_ac_lateral_20261224`
- **日期**：2026-12-24
- **复现目标论文**：Zhaoqi Gao, Linsen Yang, Zhi Yang, and Jinghuai Gao, *"Physics-Constrained Deep Learning for Attenuation Compensation of Nonstationary Seismic Data"*, IEEE Transactions on Geoscience and Remote Sensing, Vol. 63, Art. no. 4502415, 2025 (DOI: `10.1109/TGRS.2025.3541495`).
- **研究定位**：
  1. **严格复现（Part I）**：忠实复现原论文时域衰减算子 $\mathbf{L}_Q$、1D 滑窗 LSTM 网络架构、指数时间加权自监督/半监督损失函数及交替 epoch 训练策略，修复原文式 (3) 提取公因式笔误并消除原文 Section V-B 用测试井调参 $\alpha$ 的数据泄露缺陷；完整运行 1D 稀疏 5 层模型（无噪 + 15 dB 噪声，5 档 $Q$）与 Marmousi-II 2D 模型基准。
  2. **横向信息融合扩展（Part II）**：针对原论文 1D 逐道独立处理导致的高噪下同相轴抖动、深层弱反射信噪比受限问题，设计 **4 级阶梯式横向融合架构与正则消融**（`1D Base → +DipReg → +2D PatchLSTM → +2D StructNet`），并与**公平 2D 经典基线 `ACI-2D`**（横向正则反演）及**各向同性水平平滑对照组 `PCDL-2D-IsoSmooth`** 正面同台评测，检验横向信息在平缓层、陡倾断层带、强噪声（5 dB）、$Q$ 误差（±20%）、时空变 $Q(x,t)$ 以及北海 Volve 实测盲井剖面上的真实边际收益与失效边界。

---

## 1. 复现细节与原文歧义透明披露

1. **时域正演衰减矩阵 $\mathbf{L}_Q$（式 2–5）**：
   - 遵循原文式 (3) 第 4 行（修复第 5–6 行多乘 $\omega\tau$ 的笔误）：
     $$d_{\text{obs}}(\tau) = \operatorname{Re}\!\left(\frac{1}{\pi}\int_0^\infty D(0,\omega)\exp\!\left[-\frac{\omega\tau}{2Q(\tau)}\!\left(\frac{\omega}{\omega_0}\right)^{\gamma(\tau)} + i\omega\tau\!\left(\frac{\omega}{\omega_0}\right)^{\gamma(\tau)}\right]d\omega\right)$$
     其中 $\gamma(\tau) = 1/(\pi Q(\tau))$，参考频率取 Nyquist 频率 $f_0 = 1/(2\Delta t)$（与 Wang 2002/2006/2009 一致，且与论文 Fig. 3(a)、Fig. 4(b) 的衰减幅度与色散延迟高度吻合）。
   - 对于层状时变 $Q(\tau)$（如 Volve VSP 分层 $Q$ 或变 $Q$ 压力测试），严格采用原文式 (2) 的累积积分形式 $\int_0^\tau \frac{\omega}{2Q(\tau')}(\frac{\omega}{\omega_0})^{\gamma(\tau')} d\tau'$ 与 $\int_0^\tau \omega(\frac{\omega}{\omega_0})^{\gamma(\tau')} d\tau'$，在常 $Q$ 情况下精确退化为式 (3)。
   - 离散化构造 $N_t \times N_t$ 实矩阵 $\mathbf{L}_Q$，支持 PyTorch GPU 自动微分反向传播。
2. **深浅振幅平衡权重 $\mathbf{T}$**：
   - 原文未给出 $\mathbf{T}$ 的具体解析式，仅描述为随时间增长的指数函数以防浅层过拟合、深层欠拟合。本实验采用物理有界指数加权 $T(\tau) = \exp\!\left(\min\!\left(\frac{\pi f_{\text{dom}}\tau}{2 Q_{\text{eff}}},\; \ln g_{\max}\right)\right)$（默认 $g_{\max} = 5.0$，并归一化至均方根为 1），避免无界指数把深层纯噪声过度放大；并在消融中保持全方法同一 $\mathbf{T}$ 以保证公平。
3. **杜绝测试集泄露**：
   - 严格修正原文 Section V-B 使用测试井选择 $\alpha$ 的问题：Marmousi-II 中仅使用 trace 100（训练标签）与 trace 600（验证道，专门用于选超参/早停），所有非标签/非验证道（尤其 trace 400 及其余 698 道）严格留作盲测评估；Volve 实测采用纯无监督训练，井合成记录 `ref1` 全程不参与训练与调参。

---

## 2. 全量对比方法清单（零省略汇报）

### A. 经典 1D 与 2D 基线
1. `Uncomp`：未补偿观测非平稳数据 $\mathbf{D}_{\text{obs}}$。
2. `ACS`：Wang (2006) 稳定因子反 $Q$ 滤波（增益限制 $G_{\lim}$ 按噪声水平设定，零真值泄露）。
3. `ACI`：Wang et al. (2014) 1D 正则化反演衰减补偿 $\min_{\mathbf{d}} \|\mathbf{L}_Q \mathbf{d} - \mathbf{d}_{\text{obs}}\|_2^2 + \mu \|\mathbf{d}\|_2^2$（验证集选 $\mu$）。
4. `ACI_Oracle`：仅作理论上限参考，标注 `[Oracle]`（在 1D/合成测试中网格选最优 $\mu$）。
5. `ACI_2D`：**公平 2D 经典基线**，二维联合反演 $\min_{\mathbf{D}} \|\mathbf{L}_Q \mathbf{D} - \mathbf{D}_{\text{obs}}\|_F^2 + \mu_t \|\mathbf{D}\|_F^2 + \mu_x \|\mathbf{D}\nabla_x^\top\|_F^2$（含横向一阶差分正则，验证集定标）。
6. `DL_AC`：纯监督 1D LSTM 基线（仅使用标签道监督训练，无物理算子 $\mathbf{L}_Q$ 约束）。

### B. PCDL-AC 原版复现与横向融合阶梯（每个变体均在适用场景下跑 `US` 无监督与 `SS` 半监督）
7. `PCDL_1D`（Base）：忠实复现 Gao et al. (2025) 1D 滑窗 LSTM（窗长 $W=42\text{ ms}$，hidden=64，FC 64→32→1）。
8. `PCDL_1D_DipReg`（+M1，仅损失侧横向耦合）：网络架构与 `PCDL_1D` 100% 相同（零新增参数），仅在损失中加入基于**观测数据结构张量（Structure Tensor）估计倾角与相干度**的构造导向横向连续性正则 $\lambda_{\text{lat}} \mathcal{R}_{\text{dip}}(\tilde{\mathbf{D}})$，倾角完全从含噪 $\mathbf{D}_{\text{obs}}$ 估计，零真值泄露。
9. `PCDL_2D_PatchLSTM`（+M2，多道空间上下文 LSTM）：将单道时间窗 $(W, 1)$ 扩展为多道时空邻域块 $(W, 2K+1)$（$K=3$，共 7 道），经轻量空间卷积融合编码后送入与原版相同的时序 LSTM（hidden=64）+ FC，并叠加构造导向横向正则。
10. `PCDL_2D_IsoSmooth`（反例对照 / 消融）：与 `PCDL_2D_StructNet` 同等网络容量，但使用**各向同性水平平滑正则** $\|\partial_x \tilde{\mathbf{D}}\|_2^2$ 替代构造导向倾角正则，用于检验在陡倾/断层带是否发生横向抹平退化。
11. `PCDL_2D_StructNet`（+M3，完整 2D 构造感知物理约束网络）：2D 多尺度空洞残差卷积编码器（捕获多道倾角同相轴）+ 垂向双向门控循环/上下文分支（捕获随深度累积的衰减效应）+ 局部结构张量倾角/相干度通道条件输入（由 $\mathbf{D}_{\text{obs}}$ 计算）+ 构造导向保断层横向正则 $\lambda_{\text{lat}}\mathcal{R}_{\text{dip}}(\tilde{\mathbf{D}})$，经 $\mathbf{L}_Q$ 闭环训练。

---

## 3. 实验矩阵与数据集

1. **实验 E1（论文 Section III-A & III-B 1D 复现）**：
   - 5 层稀疏反射系数（0.1, 0.3, 0.5, 0.7, 0.9 s，反射系数 0.2），30 Hz Ricker，1 ms，1.0 s，$Q \in \{400, 200, 100, 50, 25\}$，无噪与 15 dB 高斯白噪各 5 组，固定随机种子 `20261224`。
2. **实验 E2（Marmousi-II 2D 基准与横向融合消融）**：
   - 数据源：官方 AGL/SEG Marmousi-II 速度模型 `D:\tmp_uqrtm_p2_geophysics_20261207\marmousi2\marmousi2_vp_12p5m_full.mat`（280×1360，$\Delta x = \Delta z = 12.5\text{ m}$），选取包含背斜与断层的经典构造核心区，按精确垂向双程走时转换并重采样至 **700 道 × 1200 ms（1 ms 采样）**，由声阻抗近似 $r = \Delta V_p / (2\bar{V}_p)$ 与 30 Hz Ricker 子波合成平稳剖面，施加常 $Q = 50$ 正演衰减。
   - **主实验 E2a（15 dB 噪声，对齐论文 Table III）** 与 **高噪压力实验 E2b（5 dB 噪声）**：对比全量 11 类方法（含 `US` 与 `SS`），划分方式：trace 100 为唯一训练标签道（$M=1$），trace 600 为唯一验证选参道，其余 698 道为严格盲测道（并单独报告全剖面、盲测 698 道、浅层 0–600 ms、深层 600–1200 ms、断层/陡倾子区、平缓子区、以及 trace 400 的 `L0` 与 `max_r / lag`）。
3. **实验 E3（稳健性与泛化压力测试）**：
   - **E3a 窗口大小消融**（验证原论文 Table IV，22/32/42/52/62 ms）。
   - **E3b $Q$ 模型误差测试**（对齐论文 Table V，$Q_{\text{used}} \in \{40, 45, 50, 55, 60\}$ 对真实 $Q=50$，对比 `PCDL_1D_US`、`PCDL_2D_PatchLSTM_US`、`PCDL_2D_StructNet_US` 与 `ACI`/`ACI_2D`）。
   - **E3c 非均匀变 $Q(x,t)$ 压力测试**：构造纵向分层 + 横向渐变 $Q(x,t) \in [35, 90]$（同时测试已知精确 $Q(x,t)$ 与仅给全局平均常 $Q$ 两种失配情况），打破原论文“全局恒定 $Q$”的强假设。
4. **实验 E4（实际资料零泄露盲井测试：北海 Volve F-11A 测线）**：
   - 数据源：Volve F-11A 井轨迹 2D 地震剖面 `posthoc_curtain.mat`（451 点 × 99 道，$\Delta t = 4\text{ ms}$，$t \in [1.2, 3.0]\text{ s}$），使用 VSP 实测分层 $Q(t)$（浅层 78.5、深层 135.2）。
   - 所有神经网络方法采用**纯无监督模式（零井标签训练）**，盲测对照 F-11A 井合成记录 `ref1`（有效目标窗 `w1`: 2.08–2.95 s），全量报告 `L0` 相关系数、最优滞后 `max_r` 与 `lag (ms)`、深层（2.0–3.0 s）谱质心与有效频带恢复、带外高频（>60 Hz）能量增长比及剖面横向相干度。

---

## 4. 预登记通过门控（冻结后严禁事后修改）

| 门控 | 名称 | 精确通过判据 |
| :--- | :--- | :--- |
| **G0** | 物理与接线完整性 | 全部单元测试通过（$\mathbf{L}_\infty = \mathbf{I}$ 误差 $<10^{-5}$、色散延迟符号正确、梯度检验 $<10^{-4}$、横向模块接线与激活梯度非零、与 1D 输出差异非零）。 |
| **G1** | 1D 原文复现门控 | E1 含噪 15 dB 场景下，`PCDL_1D_US` 在至少 4/5 档 $Q$ 上优于 `ACS` 与公平 `ACI`，且 $Q=25$ 领先 $\ge +2.0\text{ dB}$；无噪 $Q=25$ 优于 `ACS`。 |
| **G2** | Marmousi 1D 复现门控 | E2a（15 dB）盲测 698 道上，`PCDL_1D_US` 优于 1D 公平 `ACI` 与纯监督 `DL_AC`；且 `PCDL_1D_SS` 盲测 SNR 高于 `PCDL_1D_US`。 |
| **G3** | 横向融合无监督核心假说 | 在零井标签无监督模式（`US`）下，主推横向融合模型（`PCDL_2D_PatchLSTM_US` 或 `PCDL_2D_StructNet_US`）在盲测 698 道上较 `PCDL_1D_US`：E2a（15 dB）增益 $\ge +1.0\text{ dB}$、E2b（5 dB）增益 $\ge +2.0\text{ dB}$，且深层窗（600–1200 ms）与断层/陡倾子区均为正增益（无断层抹平退化）。 |
| **G4** | 公平 2D 经典基线对照 | E2a（15 dB）与 E2b（5 dB）盲测 698 道全段与深层窗上，主推横向融合无监督模型均高于公平 2D 经典基线 `ACI_2D`。 |
| **G5** | 保断层与 $Q$ 失配稳健性 | (a) 在断层/陡倾子区（E2a 或 E2b），构造导向 `PCDL_2D_StructNet_US` 不劣于各向同性平滑 `PCDL_2D_IsoSmooth_US`（SNR 差 $\ge 0$ 或更优）；(b) E3b $\pm 20\%$ $Q$ 误差与 E3c 变 $Q(x,t)$ 场景下，主推横向融合模型均保持稳定且优于 `PCDL_1D_US` 与 `ACI`。 |
| **G6** | Volve 实测零泄露门控 | E4 Volve F-11A 盲测上，主推横向融合无监督模型满足：① 深层谱质心高于 `Uncomp`；② 带外（60–125 Hz）噪声能量比未出现爆炸（相对 `Uncomp` 增长倍数 $< 3.0\times$）；③ 横向相干度 $\ge$ `PCDL_1D_US`；④ 盲井零时移相关 `L0` 未相对 `Uncomp` 出现灾难性退化（$L0 \ge L0_{\text{Uncomp}} - 0.05$）。 |

> **铁律声明**：若任何门控未通过，必须在 `RESULTS_ZH.md` 第 0 节最前方优先明示失败项及定量根因，绝不修改本方案或门控阈值，绝不隐藏任何反超主推的基线。
