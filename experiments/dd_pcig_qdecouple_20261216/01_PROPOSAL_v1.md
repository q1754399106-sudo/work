# 01_PROPOSAL_v1：`[UNVERIFIED_PROPOSAL]` 2D 波动方程深度域扩展像固定 $k_z$ 同角双差分去色估 $Q$ 与 RTM 图像损失闭环（`DD-kz` Gate-0 轻探针）

> **文档状态**：`[UNVERIFIED_PROPOSAL]`（构思与路线提案 v1，尚未经 Claude 前审冻结，尚未执行任何波动方程实验）  
> **工作模式**：`[MODE: IDEATE]`  
> **关联立项卡**：`experiments/dd_pcig_qdecouple_20261216/00_CONTEXT.md`  
> **日期**：2026-12-16

---

### 【手机 5 行速览】

1. 建议分级：[轻探针] 2D波动方程机制证伪，预估耗时 30–45 分钟。
2. 核心问题：扩展像固定k_z角道集双差分能否在真2D波场去色估Q并改图像损失？
3. 主推vs基线：DD-kz(R1)/Hausman(R2) 对 垂向谱比与始终关(B0)。
4. 止损线：去色<80%、零效应>1.5/1000或真值响应越[0.75,1.25]即放弃。
5. 最担心风险：有限窗卷积破坏逐点消色，及低信噪比下双差分杠杆臂方差反被B0反超。

---

### 0. 建议分级与 GitHub 双区路径预规划

- **建议分级**：`[轻探针]`（2D 黏声 Helmholtz 波动方程 Gate-0 机制硬证伪，预估总耗时 `30–45` 分钟）。
- **过程留痕区（本步及每步必传）**：`experiments/dd_pcig_qdecouple_20261216/`
  - Step 0：`experiments/dd_pcig_qdecouple_20261216/00_CONTEXT.md`
  - Step 1（本文件）：`experiments/dd_pcig_qdecouple_20261216/01_PROPOSAL_v1.md`（状态标注 `[UNVERIFIED_PROPOSAL]`）
  - 后续 Step 2–4：`02_REVIEW_AND_SPEC_v{k}.md`、核心源码 + `raw_results.json` + `03_EXECUTION_REPORT.md`、`04_POST_AUDIT.md` 均严格留存该过程目录。
- **正式定稿区（仅终审放行后晋升）**：`reports/DD_PCIG_QDECOUPLE_20261216_ZH.md`（若未来通过 Stage 1 扩展并获 Claude `READY` / `READY_WITH_DEFECT_TAG` 放行后，由 Codex `[MODE: ARCHIVE]` 晋升同步至 `reports/` 与 `地震衰减补偿研究/README.md`）。
- **红线**：本提案仅上传至 `experiments/dd_pcig_qdecouple_20261216/`，**严禁推送至 `reports/` 冒充定稿报告**。

---

### 1. 已知事实（带指针）vs. 待验证假设 `[HYPOTHESIS]`

#### 1.1 已证实事实（带原始文件与行号指针）

1. **垂向谱比受深浅反射率颜色差 $\Delta\beta_c$ 致命混淆且二值门控难以胜过“始终关”**：
   - `地震衰减补偿研究/id_rule_error_rates_20261216/RESULTS_ZH.md:L10,L12,L20`：真 $\eta=0$、$\Delta\beta_c=-0.15$ 时，低噪（$\sigma=0.15$）下 ID-Rule 误开率高达 `0.7465`（`volve_like`）与 `0.7302`（`viking_like`）；6 个北海实测窗临界颜色差仅为 `-0.158` 至 `-0.088`，而井上实测 $\Delta\beta_c\in[-1.15,+1.18]$。
   - `地震衰减补偿研究/eta_to_rtm_bridge_20261216/RESULTS_ZH.md:L23-L26,L190-L214`：有益补偿要求真实 $\eta > \eta^* \ge \hat{\eta}/2$（实测 5 窗平衡点为 `0.526–0.626` 倍 $\hat{\eta}$），而 C3 仅检验 $\eta>0$；在颜色先验 $\sigma_c=0.3$（真 $Q=300$）及 $\sigma_c\ge 0.6$ 时，二值门控在 `0/36` 组合上优于“始终关”。
2. **现行 RTM 图像域读谱存在“跨深压缩 vs. 随机实现方差爆炸”两难及 `J1` 系统偏小**：
   - `地震衰减补偿研究/eta_to_rtm_bridge_20261216/RESULTS_ZH.md:L11,L14,L158-L178`：生产逐频 `mono` 读谱（`rev_part_a1_strict_cv_and_id.m:L139-L143`）因单频 PSF 无垂向分辨率导致浅层泄漏，真衰减响应被压至 `0.481–0.707`、真 $\eta=0$ 读出 `+0.65` 至 `+3.52`（单位 `1000/Q`）；深度局部 `loc` 读谱（`analyse_bridge.py:L44-L63,L207-L214`）虽将响应恢复至 `0.844–1.018`，但在横向平滑 $\sigma_x=150\text{ m}$ 下真 $\eta=0$ 绝对读数剧烈波动于 `-3.78` 至 `+16.04`；且算子图像谱倾斜 `J1` 在 `56/56` 行全部 `<1`（`loc` 最低 `0.800`）。
3. **既有冻结核与历史反例边界**：
   - `地震衰减补偿研究/uq_rtm_p2_geophysics_20261207/scripts/uq_rtm_p2_core.m:L171-L285,L1023-L1079` 与 `地震衰减补偿研究/eta_to_rtm_bridge_20261216/scripts/wave_bridge.m:L85-L102` 已具备完整的频域黏声 Helmholtz 正演与逐炮正/伴随波场 `Us`、`V` 求解器，以及 `uq_tab_rel` / `eval_3moment_rel` 补偿算子。
   - `地震衰减补偿研究/README.md:L201`（`decouple_pilot_20261106`）：时域 NMO 炮检距差分估 $Q$ 因 NMO 拉伸不可用。
   - `地震衰减补偿研究/uq_rtm_p5_land_multipath_v4_20261216/RESULTS_ZH.md:L24-L29,L450-L452`：P5 多路径解耦已在 0D 49 频点 `N=4,000` 通过 6/6 Gate-0，但尚未在 2D 波动方程成像域检验。
4. **立项前 1D 解析与数值预核对事实**（在 $v(z)=1800+0.5z$、窗口 `anc=[400,700] m`, `res1=[1100,1500] m`, `res2=[1700,2100] m` 上直接积分计算）：
   - 垂向区间双程走时：$a_{0,\text{res1}}=0.6645\text{ s}$，$a_{0,\text{res2}}=1.1266\text{ s}$；在 `[14, 30] Hz` 上每单位 $\Delta\beta_c$ 对垂向谱比造成的虚假 `1000/Q` 偏差为 `-22.42`（`res1`）与 `-13.23`（`res2`），即 $\Delta\beta_c=-0.8$ 时虚假偏差达 `+17.94` / `+10.58`。
   - 固定时间频率跨角双差分（`DD-f`）在 $p\in[0,0.24]\text{ ms/m}$ 的走时杠杆臂比仅为 `0.191`（`res1`）与 `0.228`（`res2`），且在 6 独立道有限随机反射率上因 $k_z$ 错位叠加 4 份不相关谱，单次实现无噪标准差反放大至 `56.44 /1000`（为垂向 `loc` `9.41 /1000` 的 `6.0×`）。
   - 改为**固定垂向时间频率 $f_\tau$（固定 $k_z$）× 同局部张角 $\theta$ 双差分（`DD-kz`）**后，$\theta_2=38^\circ$ 时有效区间杠杆臂比增至 `0.543`（`res1`，$\Delta^2 A_{\text{int}}=0.3608\text{ s}$）与 `0.508`（`res2`，$\Delta^2 A_{\text{int}}=0.5727\text{ s}$），且在 1D 理想带色随机反射率 + Ricker 子波校验中 `DD-kz` 偏差与随机反射率标准差均归零（`0.00000 ± 0.00000`）。

#### 1.2 待验证假设 `[HYPOTHESIS]`（附证伪反例条件）

- **`[HYPOTHESIS H1]`（2D 波动方程有限窗去色与随机反射率降噪成立性）**：
  - *主张*：在真实 2D 黏声 Helmholtz 深度偏移地下偏移距扩展像 $I(x,z,h)$ 上，采用 WKB 局部相位变换提取固定 $f_\tau$ × 同张角 $\theta$ 谱并做双向中心化双差分（`DD-kz`），可将 $\Delta\beta_c\in\{-0.8,-0.4,+0.4\}$ 导致的虚假 $1000/Q$ 偏差相对垂向 `loc` 压降 $\ge 80\%$，且同步压低无噪随机反射率实现起伏、保持真衰减响应比在 `[0.75, 1.25]`。
  - *证伪反例*：若有限深度窗卷积（窗谱主瓣 $\sim 3\text{ Hz}$ 与 $S(f_\tau/\cos\theta)e^{-\pi f a\eta}$ 不可交换）、横向反射率变化 $R(x,z)$ 或有限采集孔径边缘衍射导致无噪强色差去偏 `< 80%`、或 $\eta=0, \Delta\beta_c=0$ 零效应假斜率超过 `1.5/1000`、或真衰减响应比越出 `[0.75, 1.25]`，则 H1 证伪。
- **`[HYPOTHESIS H2]`（速度梯度覆层耦合的可预测性与零误开安全性）**：
  - *主张*：在速度递增介质 $v(z)=1800+0.5z$ 中遇到“浅强深零”非均匀衰减（$Q_{\text{ovb}}=40, Q_{\text{deep}}=\infty$）时，同局部角 $\theta$ 配对因 Snell 折射（$p_{\text{anc}}>p_{\text{res}}$）引入严格为负的覆层残差 $\delta A_{\text{ovb}}(\theta)<0$（理论预测 $\hat{\eta}_{\text{pred}}\approx -4.59/1000$ 于 `res1`、$-4.16/1000$ 于 `res2`），从而天然保证零正向误开；在常速对照中 $\delta A_{\text{ovb}}\equiv 0$，残余归零。
  - *证伪反例*：若浅强深零下实测 $\hat{\eta}_{\text{DD}} > +2.0/1000$（触发正向误开），或实测与射线理论值偏离 $> 2.0/1000$，则 H2 证伪。
- **`[HYPOTHESIS H3]`（小偏移速度误差幅谱一阶平移不变性与失效边界）**：
  - *主张*：在 $\pm 3\%$ 背景偏移速度误差下，扩展像 $(z, h)$ 散焦主要引入 Fourier 相位因子而非幅度斜率，只要散焦能量仍落在 $h$ 窗平坦内区（$|h|\le 300\text{ m}$），`DD-kz` 仍能维持基本去色与可用衰减响应（相对无误差偏移量有限），但在更大速度误差下将因出窗/运动学角映射失配而失效。
  - *证伪反例*：若仅 $\pm 3\%$ 速度误差即令 `DD-kz` 在 $\eta=0$ 上产生超过 `5/1000` 的系统假正偏或令 $\eta=10/1000$ 响应跌破 `0.50`，则该机制对真实陆/海速度误差过于脆弱，须标定为严重实用瓶颈。
- **`[HYPOTHESIS H4]`（端到端 RTM 图像损失改善与内部 Hausman 融合 R2 的偏差–方差折中）**：
  - *主张*：将 `DD-kz`（R1）与内部 Hausman 颜色诊断融合（R2，基于 $\hat{\Delta}=\hat{\eta}_{\text{V}}-\hat{\eta}_{\text{DD}}$ 的方差加权收缩）接入 `W1b20 / UQWSym20` 算子后，在强色差（$|\Delta\beta_c|\ge 0.4$）下可显著降低相对垂向 B0（ID-Rule）的 RTM 图像损失，并在 $\eta=0$ 强色差上阻断大规模误开恶化；在无色差加噪场景下，R2 可部分收回 R1 相对 B0 的杠杆臂方差损失。
  - *证伪反例*：若在强色差 + 中等噪声下 R1/R2 的图像损失未能优于垂向 B0，或在中等色差下 R2 因 pre-test 偏置反较 R1 严重恶化而无净优势，则 H4 证伪或 R2 淘汰。

---

### 2. 候选路线对比矩阵

| 路线 | 核心思路 | 针对痛点 | 关键前提假设 | 主要失效边界 | 复杂度与算力开销 |
|---|---|---|---|---|---|
| **B0（最简强基线）** | 既有零偏移距像垂向谱比（生产 `mono` + 局部 `loc`）+ ID-Rule v1.0 二值开关 + `Always-OFF (R0)` | 提供无色差时的最大垂向走时杠杆臂 $a_0$ 参考上限 | 深浅反射率同色（$\Delta\beta_c\approx 0$）、无跨深泄漏（`loc`） | 任意 $|\Delta\beta_c|\ge 0.15$ 即触发 `73%–75%` 假正误开；`mono` 跨深压缩 `0.48–0.71`；`loc` 随机实现方差大 | 极低（无需 $h$ 扩展像；基准耗时 `1×`） |
| **R1（主推：`DD-kz` 扩展像固定 $k_z$ 同角双差分）** | 对深度加窗扩展像 $I(x,z,h)$ 做 WKB 局部 $(f_\tau,\theta)$ 变换，在固定 $f_\tau$ × 同局部张角 $\theta$ 网格上执行双向中心化双差分回归估 $\hat{\eta}_{\text{DD}}$，再门控接入 RTM 算子 | 同步根除 $\Delta\beta_c$ 颜色混淆、有限窗随机反射率实现方差、任意子波 $S(f)$ 与 `mono` 跨深泄漏 | 局部层状平滑 $v(z)$、有效张角覆盖达 $\theta_{\max}\ge 35^\circ$、单次散射、散焦能量位于 $|h|\le h_{\text{flat}}$ 内 | 低 SNR 且 $\Delta\beta_c\approx 0$（杠杆臂约 $0.51\text{–}0.54\,a_0$ 致加性噪声方差放大约 $2\times$–$3\times$）；强陡倾/强横向变速破坏 $k_h/k_z=\tan\theta$；速度梯度下强覆层 $Q$ 产生可预测负偏（需显式标定）；窄孔径（$\theta_{\max}<20^\circ$） | 中等（与 B0 共用同一批 Helmholtz LU，仅在成像叠加步增加 $n_h=81$ 横向位移乘加，预估总耗时 `30–45` 分钟） |
| **R2（备选：内部 Hausman 颜色诊断 + 方差加权融合 `DD+Vert`）** | 令 $\hat{\Delta}=\hat{\eta}_{\text{loc}}-\hat{\eta}_{\text{DD}}$ 作为无井内部颜色偏差统计量，结合 8 块刀切协方差构造经验贝叶斯收缩权重 $w_{\text{V}}\in[0,1]$，平滑融合 $\hat{\eta}_{\text{loc}}$ 与 $\hat{\eta}_{\text{DD}}$ | 缓解 R1 在无色差高噪场景下的杠杆臂方差代价，同时在强色差时退向 R1 | 8 块横向刀切能较准确估计 $\operatorname{Var}(\hat{\eta}_{\text{DD}})$、$\operatorname{Var}(\hat{\eta}_{\text{loc}})$ 与 $\operatorname{Cov}$；强色差下 $|\hat{\Delta}|$ 显著超噪 | **中等色差临界区**（$|\delta|\approx \sigma_{\text{DD}}$）存在经典 pre-test / Hodges 偏置风险，可能吸入部分颜色偏差；横向块数少（$N_b=8$）时方差与协方差估计噪声影响权重稳定性 | 几乎零额外开销（在 R1 与 B0 已有输出上纯 Python 毫秒级闭式计算） |

**必答：在什么具体条件下，最简基线 B0 有可能反超主推路线 R1？**
1. **无色差（$|\Delta\beta_c| \lesssim 0.05$）且中低信噪比（炮集 SNR $\lesssim 10\text{ dB}$）**：此时 B0（`loc`）无系统偏差，且垂向走时杠杆臂 $a_0$ 约为 R1（$\theta_{\max}=38^\circ$）有效杠杆臂 $\Delta^2 A_{\text{unif}}$ 的 `2.0–2.3×`；加性观测噪声主导误差时，R1 估计方差约为 B0 的 `4–6×`，B0 会在 $\hat{\eta}$ RMSE 与 RTM 图像损失上稳定反超 R1。
2. **窄采集孔径或深目标小张角（$\theta_{\max} < 20^\circ$）**：此时 $\Delta^2 A_{\text{int}}/a_0 < 0.12$，R1 杠杆臂塌缩、噪声放大 `> 8×`，B0 必然反超 R1。
3. **强偏移速度误差（$|\delta v/v| \gtrsim 5\%$–$8\%$）或强陡倾复杂构造（倾角 $|\phi| > 25^\circ$）**：扩展像散焦跑出 $h$ 窗或水平偏移距近似破坏角度映射，B0（仅依赖零偏移距垂向谱比）可能比失配的 R1 更稳健。
4. **强烈浅覆层衰减 + 弱深层真实衰减的强速度梯度工区（$\eta_{\text{ovb}}\gg \eta_{\text{int}}>0$ 且 $dv/dz$ 很大）**：若不对 R1 的 Snell 速度梯度负覆层项 $\delta A_{\text{ovb}}\eta_{\text{ovb}} < 0$ 做修正，R1 会系统低估甚至误关真深层衰减，而垂向 B0（在 $\Delta\beta_c\approx 0$ 时）能正确检出深层正衰减。

---

### 3. 主推路线的机制与数学/算法推导

#### 3.1 2D 波动方程深度偏移扩展像与 WKB 局部 $(f_\tau, \theta)$ 变换

沿用冻结 `uq_rtm_p2_core.m` 的频域黏声 Helmholtz 正演与伴随波场求解器，对每个频率 $f_j$ 和炮 $s$ 求解正向波场 $U_s(z, x; f_j)$ 与伴随波场 $V_s(z, x; f_j)$。在目标深度带与横向内区直接叠加形成**实值深度域水平地下偏移距扩展像**（先对频率求和以彻底消除 `mono` 的跨深泄漏）：
$$I(x, z, h) = \sum_{j=1}^{N_f} \sum_{s=1}^{N_s} \operatorname{Re}\!\Big[\omega_j^2 \, U_s^*(z, x-h; f_j)\, V_s(z, x+h; f_j)\Big]$$
其中 $x\in [x_{\min}, x_{\max}]$，$h \in [-h_{\max}, +h_{\max}]$（步长 $\Delta h = \Delta x = 10\text{ m}$）。为压制极低波数背向散射假象而不引入频率相关的幅谱扭曲，仅在成像带外保留标准 $z$-高通或验证带内（$f_\tau \in [12, 24]\text{ Hz}$）拉普拉斯前/后差异（归一化拉普拉斯算子给出与 $f$ 无关的 $\cos^2\theta$ 因子，在双差分中自动消去）。

在每个深度窗口 $w \in \{\text{anc}, \text{res1}, \text{res2}\}$（中心深度 $z_w$，局部速度 $v_w = v(z_w)$），设目标**垂向时间频率**为 $f_\tau$（量纲 $\text{Hz}$），局部**反射张角**为 $\theta \in [0, \theta_{\max}]$（弧度）。按 Snell 定律与 Sava–Fomel 运动学关系，该 $(f_\tau, \theta)$ 分量对应：
- 真实时间频率：$f(f_\tau, \theta) = \dfrac{f_\tau}{\cos\theta}$（量纲 $\text{Hz}$）；
- 局部射线参数：$p_w(\theta) = \dfrac{\sin\theta}{v_w}$（量纲 $\text{s/m}$）；
- 垂向波数与地下偏移距波数：$k_z(z; f_\tau, \theta) = 4\pi \dfrac{f_\tau}{\cos\theta}\sqrt{v(z)^{-2} - p_w(\theta)^2}$（在 $z=z_w$ 处精确等于 $\dfrac{4\pi f_\tau}{v_w}$，与 $\theta$ 无关），$k_h(f_\tau, \theta) = \pm 4\pi \dfrac{f_\tau \tan\theta}{v_w}$。

为消除窗口内速度梯度 $v(z)$ 引起的 $\pm 4\%$ 垂向波数展宽，定义**WKB 局部 $(f_\tau, \theta)$ 变换**：
$$\Phi_w(z; f_\tau, \theta) = 4\pi \frac{f_\tau}{\cos\theta}\int_{z_w}^{z}\sqrt{v(z')^{-2} - \frac{\sin^2\theta}{v_w^2}}\,dz'$$
$$\widetilde{I}_w^{\pm}(x; f_\tau, \theta) = \sum_{z \in w} \sum_{|h|\le h_{\max}} W_z(z)\, W_h(h)\, I(x, z, h)\,\exp\!\Big(-i\,\Phi_w(z; f_\tau, \theta) \mp i\,4\pi\frac{f_\tau \tan\theta}{v_w}\,h\Big)\,\Delta z\,\Delta h$$
对左右对称张角合并功率并沿横向窗口 $X$（或第 $b\in\{1,\dots,8\}$ 个横向刀切块 $X_b$）平均得对数振幅谱：
$$E_w(x; f_\tau, \theta) = \frac{1}{2}\Big(|\widetilde{I}_w^+(x; f_\tau, \theta)|^2 + |\widetilde{I}_w^-(x; f_\tau, \theta)|^2\Big), \qquad L_w(f_\tau, \theta) = \frac{1}{2}\ln\!\left(\frac{1}{|X|}\sum_{x\in X} E_w(x; f_\tau, \theta) + \epsilon\right)$$
（注：$\epsilon = 10^{-30}\max E_w$ 仅防数值零溢出。）

#### 3.2 定理 1（固定 $k_z$ 同角双差分消元恒等式）与定理 2（速度梯度覆层耦合与方差界）

在局部一次散射 WKB 近似下，对于任意震源子波谱 $S(f)$、任意垂向反射率实现谱 $R_w(f_\tau)$（无论其是否满足幂律颜色 $f_\tau^{\beta_c}$ 或含任意薄层陷波）、以及仅依赖张角的几何/AVO/倾斜因子 $G_w(\theta)$，窗口 $w$ 的对数振幅谱满足：
$$L_w(f_\tau, \theta) = \ln|S(f_\tau/\cos\theta)| + \ln|R_w(f_\tau)| + \ln|G_w(\theta)| - \pi \frac{f_\tau}{\cos\theta}\, T_w^*(\theta)$$
其中 $T_w^*(\theta) = 2\int_0^{z_w} \dfrac{\eta(z')\,dz'}{v(z')\sqrt{1 - p_w(\theta)^2 v(z')^2}}$ 为该张角双程总 $t^*$。定义深度差分 $\Delta_z L(f_\tau, \theta) = L_{\text{res}}(f_\tau, \theta) - L_{\text{anc}}(f_\tau, \theta)$：
1. **震源子波精确消去**：因两侧张角 $\theta$ 相同，$f_\tau/\cos\theta$ 相同，故 $\ln|S(f_\tau/\cos\theta)|$ 在 $\Delta_z L$ 中**逐点精确抵消**；
2. **任意反射率颜色与随机实现起伏精确消去**：$\Delta_z L(f_\tau, \theta)$ 中反射率项 $\ln|R_{\text{res}}(f_\tau)| - \ln|R_{\text{anc}}(f_\tau)|$ **仅依赖 $f_\tau$ 而与 $\theta$ 无关**！对矩阵 $\Delta_z L(f_{\tau,m}, \theta_k)$ 沿 $f_\tau$ 与 $\theta$ 执行**双向中心化（Two-Way Fixed Effects）**：
   $$\widetilde{\Delta_z L}(f_{\tau,m}, \theta_k) = \Delta_z L(f_{\tau,m}, \theta_k) - \overline{\Delta_z L}(\cdot, \theta_k) - \overline{\Delta_z L}(f_{\tau,m}, \cdot) + \overline{\Delta_z L}(\cdot, \cdot)$$
   不仅完全消去任意纯角度项 $\ln|G_{\text{res}}(\theta)/G_{\text{anc}}(\theta)|$，而且**逐点精确消去任意纯 $f_\tau$ 项（含 $\Delta\beta_c\ln f_\tau$、任意非幂律薄层谱与随机反射率实现起伏）**！
3. **精确灵敏度核与闭式估计量（R1：`DD-kz`）**：
   定义已知速度模型射线积分出的总双程走时 $a_{\text{tot}}(z, p) = 2\int_0^z \frac{dz'}{v(z')\sqrt{1-p^2 v(z')^2}}$，以及等效时间拉伸走时差：
   $$A_{\text{unif}}(\theta) = \frac{a_{\text{tot}}(z_{\text{res}}, p_{\text{res}}(\theta)) - a_{\text{tot}}(z_{\text{anc}}, p_{\text{anc}}(\theta))}{\cos\theta} = \underbrace{\frac{a_{\text{int}}(z_{\text{anc}}\!\to\! z_{\text{res}}, p_{\text{res}}(\theta))}{\cos\theta}}_{A_{\text{int}}(\theta)} + \underbrace{\frac{a_{\text{tot}}(z_{\text{anc}}, p_{\text{res}}(\theta)) - a_{\text{tot}}(z_{\text{anc}}, p_{\text{anc}}(\theta))}{\cos\theta}}_{\delta A_{\text{ovb}}(\theta)\,\le\,0}$$
   令设计矩阵双向中心化核为 $\widetilde{X}(f_{\tau,m}, \theta_k) = -\pi(f_{\tau,m} - \bar{f}_\tau)\big(A_{\text{unif}}(\theta_k) - \bar{A}_{\text{unif}}\big)$，则主推闭式估计量为：
   $$\hat{\eta}_{\text{DD}} = \frac{\sum_{m,k} \widetilde{X}(f_{\tau,m}, \theta_k)\,\widetilde{\Delta_z L}(f_{\tau,m}, \theta_k)}{\sum_{m,k} \widetilde{X}(f_{\tau,m}, \theta_k)^2}$$
   - **均匀衰减（$\eta_{\text{ovb}}=\eta_{\text{int}}=\eta$）**：理论期望 $\mathbb{E}[\hat{\eta}_{\text{DD}}] = \eta$（无偏，斜率响应 $=1$）；
   - **浅强深零非均匀衰减（$\eta_{\text{ovb}}>0, \eta_{\text{int}}=0$）**：当 $dv/dz=0$ 时 $\delta A_{\text{ovb}}\equiv 0 \implies \hat{\eta}_{\text{DD}}=0$；当 $dv/dz>0$ 时 $\delta A_{\text{ovb}}(\theta)<0$，产生严格可解析预测的负向保守偏移 $\hat{\eta}_{\text{pred,ovb}} = \frac{\operatorname{Cov}_\theta(A_{\text{unif}}, \delta A_{\text{ovb}})}{\operatorname{Var}_\theta(A_{\text{unif}})}\eta_{\text{ovb}} < 0$（绝不触发正向误开）。
4. **备选路线 R2（内部 Hausman 颜色诊断 + 方差加权收缩融合）**：
   沿横向将成像内区均分为 $B=8$ 个等宽子块，按留一刀切同时计算 $(\hat{\eta}_{\text{loc}}^{(-b)}, \hat{\eta}_{\text{DD}}^{(-b)})$ 及其 $2\times 2$ 刀切协方差阵 $\widehat{\Sigma} = \begin{pmatrix} s_{\text{V}}^2 & s_{\text{VD}} \\ s_{\text{VD}} & s_{\text{D}}^2 \end{pmatrix}$。定义内部颜色偏差检验量 $\hat{\Delta} = \hat{\eta}_{\text{loc}} - \hat{\eta}_{\text{DD}}$ 与差值方差 $s_\Delta^2 = \max(s_{\text{V}}^2 + s_{\text{D}}^2 - 2 s_{\text{VD}},\, 10^{-12})$。在无先验颜色方差下，最小均方误差经验贝叶斯融合权重（相对 R1 的线性组合 $\hat{\eta}_{\text{R2}} = w_{\text{V}}\hat{\eta}_{\text{loc}} + (1-w_{\text{V}})\hat{\eta}_{\text{DD}}$）为：
   $$w_{\text{V}} = \operatorname{clip}\!\left(\frac{s_{\text{D}}^2 - s_{\text{VD}}}{s_\Delta^2 + \max(\hat{\Delta}^2 - s_\Delta^2,\, 0)},\; 0,\; 1\right)$$
   - 当无色差（$\hat{\Delta}^2 \le s_\Delta^2$）时，退化为最优最小方差线性组合（接近低方差垂向 $\hat{\eta}_{\text{loc}}$）；
   - 当强色差（$\hat{\Delta}^2 \gg s_\Delta^2$）时，$w_{\text{V}} \to 0$，平滑切换至去色 $\hat{\eta}_{\text{DD}}$；同时输出无井颜色诊断量 $\widehat{\Delta\beta_c} = -\frac{K_{\text{V}}}{g_{\text{V}}}\hat{\Delta}$。
5. **端到端 RTM 门控与图像损失接入**：
   对 B0（`mono`/`loc`）、R1（`DD-kz`）与 R2（`Hausman-Fuse`）统一应用相同规则的 C2+C3 门控（$\hat{\eta} \in (1/600, 1/30)$ 且刀切单侧 $t_7 > 2.3646$；同时单列诊断版平衡点门槛 $t_7 > 4.73$ 以对照 `eta_to_rtm_bridge` 推论 3a），将所得 $\hat{\eta}_{\text{use}}$ 送入冻结 `uq_tab_rel` / 逐炮精确求和生成补偿像（`ideal`, `W1b20`, `UQWSym20`），计算相对无衰减参考像的 Hann 加窗归一化均方误差 $L_{\text{img}}$（与 `analyse_bridge.py:L152` 逐字一致）。

#### 3.3 关键参数定标表（全部附物理/采样推导依据，零拍脑袋常数）

| 参数 | 冻结初值 | 物理与采样定标依据 |
|---|---|---|
| 空间网格 `dx` / 域宽 `x_in` / 域深 `z_in` | `10 m` / `[0, 5600] m` (`nxi=561`) / `[0, 2200] m` (`nzi=221`) | 保证中心成像区 `x ∈ [1800, 3800] m`（宽 `2000 m`，8 块每块 `250 m`）距炮阵边界 `≥ 1700 m`；在 `z=2100 m`、$\theta=38^\circ$（$p=0.22\text{ ms/m}$）处射线半偏距仅 `1266 m`，留出 `> 430 m` Fresnel 安全余量 |
| 炮检布设 `dx_s` / `dx_r` | `dx_s = 40 m`（`x_s ∈ [100, 5500] m`, `136` 炮）；`dx_r = 20 m`（`281` 道） | 空间无假频条件 $\Delta x_s < \frac{1}{2 f_{\max} p_{\max}} = 58.8\text{ m}$（在 `34 Hz, p=0.25 ms/m` 下），取 `40 m` 提供 `1.47×` Nyquist 余量（修复 `wave_bridge.m` `80 m` 宽角假频） |
| 频率轴 `freqs` 与 `df` | `10.0 : 0.40 : 34.0 Hz`（`61` 频点） | `z=2100 m`、$p=0.24\text{ ms/m}$ 处最大双程走时 $T_{2\text{way}}=2.218\text{ s}$，取 `df = 0.40 Hz` 使 $T_{\text{wrap}} = 2.50\text{ s} > 2.26\text{ s}$，彻底杜绝时间卷绕 |
| 地下偏移距窗 `h_max` / `dh` / 窗型 | `h ∈ [-400, +400] m`（`dh = 10 m`, `nh = 81`），Tukey 窗（`|h| ≤ 300 m` 平顶，外 `100 m` 余弦渐变） | $\Delta\tilde{k}_h = 1/810\text{ cyc/m}$，在 $f_\tau=18\text{ Hz}$ 提供约 `4°` 张角分辨率；且 `|h| ≤ 300 m` 平顶区完整包络 $\pm 3\%$ 速度误差导致的 `~80 m` 散焦偏移；$x\pm h\in[1400, 4200]\text{ m}$ 远离边界 |
| 垂向时间频率带 $f_\tau$ 与张角网格 $\theta$ | $f_\tau \in [12.0, 24.0]\text{ Hz}$（步长 `0.5 Hz`, `25` 点）；$\theta \in \{0^\circ, 12^\circ, 20^\circ, 26^\circ, 32^\circ, 38^\circ\}$（`6` 节点） | 在 $\theta_{\max}=38^\circ$（$\cos 38^\circ=0.788$）下，映射时间频率 $f = f_\tau/\cos\theta \in [15.2, 30.5]\text{ Hz}$，100% 落入 `[10, 34] Hz` 内部无边界展宽带；`d2A_int/a0` 达 `0.543 (res1)` / `0.508 (res2)` |
| 速度与深度窗口 | $v(z) = 1800 + 0.5z$（另加常速 $v=2400\text{ m/s}$ 覆层对照）；`anc=[400,700]`, `res1=[1100,1500]`, `res2=[1700,2100] m` | 直接对齐 `wave_bridge.m:L21,L27` 以便与 `eta_to_rtm_bridge_20261216` 逐项可比；深度窗加 Hann 窗 |
| 压力测试定标 | ① $Q_{\text{ovb}}=40$（$z\le 750\text{ m}$）+$Q_{\text{deep}}=\infty$；② 炮集加白噪 `SNR = 15 dB / 6 dB`（以目标反射带 RMS 计）；③ $v_{\text{mig}} = (1 \pm 0.03)v_{\text{true}}$；④ 块状随机层厚（指数分布薄层非幂律）与 $10^\circ$ 倾角反射体 | 覆盖陆/海最关键的四类反演犯罪破除情景，且总 LU 次数控制在 6–7 组以内，30–45 分钟可完赛 |

#### 3.4 预期代码接线位置与“开启 vs. 关闭”变化特征

- **只读复用冻结核**：`uq_rtm_p2_geophysics_20261207/scripts/uq_rtm_p2_core.m` 的 `make_visco_vel (L1023)`、`helm_op_visco (L1044)`、`solve_helm_shot (L1073)`、`solve_helm_adj (L1077)`、`uq_tab_rel (L171)`、`laplacian_norm_2d_batch (L306)`。
- **新脚本预期结构（独立目录 `experiments/dd_pcig_qdecouple_20261216/scripts/`）**：
  1. `wave_ext_pcig.m`：求解 2D Helmholtz `Us`, `V` → 在目标深度带计算并落盘扩展像 $I(x,z,h)$（实值 `float32`，本地缓存不入库）及零偏移距频域像（用于 `mono`/`loc` 基线与 RTM 补偿图像损失评测）；
  2. `dd_pcig_estimator.py`：实现 WKB 局部 $(f_\tau, \theta)$ 变换（含单位平面波峰值与正负角对称单测）、`DD-f` 消融对照、`DD-kz` 主推（R1）、8 块刀切协方差 + Hausman 融合（R2）及 RTM 图像损失闭环评测；
  3. `render_and_audit.py`：直接从 `raw_results.json` 零省略渲染全量表与“反超主推/恶化项核查”行。
- **“开启 vs. 关闭”激活特征（供 Codex 接线核查与 Claude 后审）**：
  - 将扩展像角度范围退化为单角度 $\theta=\{0^\circ\}$ 时，WKB 变换必须与 `loc` 在机器精度内一致；
  - 将双向中心化的 $\theta$-去均值关闭（仅做单深度差分）时，`DD-kz` 必须退化为垂向 `loc` 且在 $\Delta\beta_c=-0.8$ 上重新暴露 `+10..+18 /1000` 虚假正偏；
  - 开启双向中心化 `DD-kz` 后，$\Delta\beta_c=-0.8$ 的虚假正偏必须出现量级跃降（预期降低 `> 8 /1000`），且在 R2 中 $|\hat{\Delta}|$ 随 $|\Delta\beta_c|$ 增大单调驱动 $w_{\text{V}}$ 从接近 `1` 降至接近 `0`。

---

### 4. 阶梯消融建议（逐级隔离单一变量）

| 阶梯层级 | 方法标识 | 相对上一级唯一新增变量 | 预期可检验效应 |
|---|---|---|---|
| **Base** | `B0_mono` | 生产逐频 `mono` 读谱 + ID-Rule v1.0 | 复现 `eta_to_rtm_bridge` 的 `0.48–0.71` 跨深压缩与强色差误开 |
| **+M1** | `B0_loc` | **仅改为深度局部化频和后读谱**（消除跨深泄漏） | 响应比由 `~0.6` 升至 `~0.9–1.0`，但强色差偏差增大至全额且随机实现方差大 |
| **+M2** | `Abl_DD_f` | **仅在扩展像上引入固定时间频率 $f$ 的深度×$p$ 双差分** | 期望颜色偏下降，但受有限随机反射率 $k_z$ 错位 + 小杠杆臂影响，方差大幅恶化（验证“为何不能直接用固定 $f$”） |
| **+M3（R1 主推）** | `R1_DD_kz` | **仅将固定 $f$ 升级为固定垂向频率 $f_\tau$（固定 $k_z$）× 同局部角 $\theta$ 的 WKB 双差分** | 同步压低强色差偏差与无噪随机反射率方差，且杠杆臂翻倍以上；检验强色差图像损失改善与高噪杠杆臂代价 |
| **+M4（R2 备选）** | `R2_Hausman` | **仅在 R1 与 `B0_loc` 间加入 8 块刀切内部 Hausman 颜色诊断方差加权收缩** | 检验能否在无色差加噪时收回部分方差损失、同时在强色差时保持接近 R1 的去色安全性（并显式监测中等色差 pre-test 偏置） |

*(注：每级同步输出 `Always-OFF (R0)` 与真值 `Oracle`，并在 R1/R2 接入 RTM 算子时并列汇报标准 $t_7>2.3646$ 与平衡点 $t_7>4.73$ 两档门槛以防把门槛紧缩功劳混给前端机制。)*

---

### 5. 最小证伪探针与三类防自欺对照建议

#### 5.1 Gate-0 硬止损判据（在 2 个盲确认种子上一次性机械裁决，任一核心项不达标即止损，严禁事后放宽）

1. **去色抑偏硬门槛（`G0_COLOR`）**：在无噪 $\eta=0$、强色差 $\Delta\beta_c\in\{-0.8,-0.4,+0.4\}$ 全部 6 个（种子×窗口或按窗汇总）条件下，R1（`DD-kz`）相对 `B0_loc` 的虚假 `1000/Q` 偏差绝对值压降 **$\ge 80\%$**，且 R1 残余绝对偏差 **$|\hat{\eta}_{\text{DD}}|\le 2.0/1000$**。
2. **零效应与覆层剥离防作弊门槛（`G0_NULL`）**：
   - 无色差零衰减（$\eta=0, \Delta\beta_c=0$）下，有限孔径衍射引起的假斜率 **$|\hat{\eta}_{\text{DD}}|\le 1.5/1000$**；
   - 浅强深零非均匀衰减（$Q_{\text{ovb}}=40, Q_{\text{deep}}=\infty$）：常速对照下 $|\hat{\eta}_{\text{DD}}|\le 2.0/1000$；梯度速 $v(z)=1800+0.5z$ 下**严禁正向误开**（$\hat{\eta}_{\text{DD}}\le +2.0/1000$ 且门控输出 `OFF, 1.000×`），同时实测与定理 2 理论预测值之差 $|\hat{\eta}_{\text{DD}}-\hat{\eta}_{\text{pred,ovb}}|\le 2.0/1000$。
3. **真值恢复硬门槛（`G0_TRUTH`）**：在无噪 $\eta\in\{4, 10\}/1000$（含无色差与 $\Delta\beta_c=-0.8$ 强色差）上，R1 对真衰减的估计响应比 $\hat{\eta}_{\text{DD}}/\eta$ 全部落在 **`[0.75, 1.25]`**（彻底摆脱 `mono` 的 `0.48–0.71` 压缩）。
4. **端到端图像损失闭环门槛（`G0_IMG`）**：在强色差（$|\Delta\beta_c|\ge 0.4$，含无噪与 `15 dB` 噪声）接入 `W1b20` 与 `UQWSym20` 后，R1/R2 的平均归一化图像损失 $L_{\text{img}}$ 严格低于垂向 `B0_loc` 与 `B0_mono`（ID-Rule），且在 $\eta=0$ 强色差上相对 `Always-OFF` 的恶化量不超过 B0 恶化量的 **`20%`**。
5. **压力边界诚实披露门槛（`G0_STRESS`，记录与定界，不强求全胜 B0）**：完整输出 `SNR = 15 dB / 6 dB`、$\delta v/v = \pm 3\%$、块状非幂律薄层与 $10^\circ$ 倾角全量指标，明确标出 R1 何时退化及 B0 反超 R1 的具体条件。

#### 5.2 三类必跑防自欺对照实验

1. **合成真值闭环测试**：
   - ① 1D/平面波解析单元闭环（验证 WKB 变换峰值位置、Ricker 子波消去精度 `< 1e-12`、带色随机反射率恢复真 $\eta=10/1000$ 误差 `< 1e-12`）；
   - ② 2D 黏声 Helmholtz 真实波场真值闭环（$\eta\in\{4, 10\}/1000 \times \Delta\beta_c\in\{0,-0.8,-0.4,+0.4\}$，在 2 个全新盲种子上核验真值恢复与端到端图像损失）。
2. **零效应 / 置换破坏对照（排泄漏与排假斜率）**：
   - ① **真 $\eta=0$ 零衰减 × 全色差对照**（$\Delta\beta_c\in\{0,-0.8,-0.4,+0.4\}$）：检验有限孔径衍射、Laplacian 权或插值是否制造虚假正衰减斜率；
   - ② **浅强深零覆层零效应对照**（$Q_{\text{ovb}}=40, Q_{\text{deep}}=\infty$）：检验深部零衰减是否被浅层强吸收污染；
   - ③ **角度标签随机置换破坏对照（Permutation Null）**：将 $\Delta_z L(f_\tau, \theta_k)$ 的张角列标签 $\theta_k$ 沿角度轴随机打乱 `500` 次（固定 $f_\tau$ 结构），R1 估计均值须归零（$|\bar{\hat{\eta}}_{\text{perm}}| < 0.3/1000$），证明非零信号确源于与 $A_{\text{unif}}(\theta)$ 严格绑定的物理角度走时增长，而非伪相关或代码泄漏。
3. **退化极限检验**：
   - ① 角度集退化至单角 $\theta=\{0^\circ\}$ 且关闭角度去均值时，输出与垂向 `loc` 谱比在机器精度（$< 10^{-12}$）内一致；
   - ② R2 中人为置 $\hat{\Delta}\to \infty$（强色差极限）时 $w_{\text{V}}\to 0$，输出与 R1 逐位一致；人为置 $s_{\text{V}}^2 \to 0, \hat{\Delta}=0$ 时 $w_{\text{V}}\to 1$，输出与 `B0_loc` 逐位一致；
   - ③ 补偿开关置 `OFF`（$\hat{\eta}_{\text{use}}=0$）时，RTM 输出与 `Always-OFF` 差值 $\le 10^{-12}$。

---

### 6. 预期优势与限制（对称陈述）

- **预期优势**：
  1. **首次在 2D 波动方程成像域从物理内部打破 $\Delta\beta_c$ 反射率颜色壁垒**：无需穿井测井/VSP 即可在成像道集内部同时消去任意震源子波、深浅反射率颜色差与有限窗随机反射率起伏，直接补齐 `id_rule_error_rates_20261216` 与 `eta_to_rtm_bridge_20261216` 揭示的核心缺口；
  2. **同步缓解“跨深压缩”与“单次实现高方差”两大读谱病灶**：先频和成像后深度加窗消除 `mono` 跨深泄漏，固定 $k_z$ 跨角消去随机实现起伏缓解 `loc` 高方差；
  3. **将 P5 多路径理念真正升维至 2D 波动方程**：并与外部锚点路线天然互补（有井时可作跨链一致校验，无井时提供独立于垂向谱比的内部颜色诊断量 $\widehat{\Delta\beta_c}$）；
  4. **小速度误差下的幅谱一阶稳健性 `[HYPOTHESIS]`**：相比时域 NMO 拉伸或纯相位解耦，$(z,h)$ 扩展像幅谱对窗口内小散焦具一阶平移不变性。
- **明确限制与代价**：
  1. **加性噪声下的杠杆臂方差代价**：在 $\theta_{\max}=38^\circ$ 下有效走时杠杆臂约为垂向的 `0.51–0.54` 倍（无色差低 SNR 下方差高于垂向 B0，不能替代垂向基线成为全工况通吃方法）；
  2. **速度梯度下的负向覆层耦合边界**：在强速度梯度 + 强浅层衰减（$Q_{\text{ovb}}\ll Q_{\text{deep}}$）时，同角配对产生可预测但非零的负偏移 $\delta A_{\text{ovb}}\eta_{\text{ovb}}<0$，若目标层同时存在弱正衰减可能造成欠估或误关；
  3. **强孔径与构造前提**：需要宽张角满覆盖（$\theta_{\max}\ge 30^\circ\text{–}38^\circ$）与缓–中等倾角平滑速度体；对深部窄孔径、复杂盐下或陡倾构造（$|\phi|>25^\circ$），水平偏移距近似与局部平面波映射将退化；
  4. **声波 Born 近似边界（未含弹性 AVO 频变调谐与多次波）**：本轮 Gate-0 仅在 2D 黏声一次散射波动方程验证（虽已纳入速度误差、加噪、非均匀 Q 与非幂律薄层，但尚不含弹性 P-SV 转换波、面波与多次波），通过后仍不得直接外推至真实陆地强面波或宽方位 3D 弹性资料；
  5. **计算与存储代价**：生成 $n_h=81$ 扩展像使成像循环内存与计算量高于常规零偏移距 RTM（在 2D 轻探针内可控于 `30–45` 分钟，推广至 3D 时需采用稀疏 $x$ 抽样或局部微窗口扩展像）。

---

### 7. 给 Claude 前审的自曝风险清单（请重点红队排查）

1. **有限深度窗卷积对逐点消色的真实破坏程度**：定理 1 的 $\ln|R_w(f_\tau)|$ 逐点消元在无限长窗下精确成立，但在真实 `300–400 m` Hann 深度窗（主瓣约 `3 Hz`）内，卷积与 $e^{-\pi (f_\tau/\cos\theta)a\eta}$ 及 $S(f_\tau/\cos\theta)$ 并不严格交换；请 Claude 评估是否需要补充更宽窗（如 `500 m`）或多锥谱（multi-taper）敏度排查，以及 `G0_COLOR` `≥80%` 门槛是否会被有限窗边缘卷积卡死。
2. **速度梯度覆层负偏移 $\delta A_{\text{ovb}}$ 与 `G0_NULL` 判据的公平性**：当 $v(z)=1800+0.5z$、$Q_{\text{ovb}}=40, Q_{\text{deep}}=\infty$ 时，定理 2 预测 `DD-kz` 读出约 `-4.6 /1000`（而非 `0`）；我已提出同时跑“常速 $v=2400$ 零覆层耦合对照”和“梯度速核对理论预测值 $\pm 2.0/1000$ + 零正向误开”，请 Claude 审视这是否构成对方法短板的变相放宽，或应强制探索显式两层覆层修正项。
3. **2D 横向反射率相关长度与 $x\pm h$ 空间足迹错配**：`wave_bridge.m:L57-L58` 中随机反射率横向高斯平滑 $\sigma_x=150\text{ m}$，扩展像最大偏移 $h_{\max}=400\text{ m}$ 跨越了多个横向相关长度；大张角与小张角在 $x\pm h$ 处采样的横向反射率微有不同，可能导致 2D 随机实现抵消不如 1D 理想；请 Claude 排查横向反射率相关长度设置与 8 块刀切独立性（每块 `250 m` 与 $\sigma_x=150\text{ m}$ 存在块间相关，类似 `id_rule_error_rates` 的 $\rho=0.2$ 效应！）。
4. **R2（Hausman 融合）在 $B=8$ 块与中等色差区的隐蔽风险**：仅 8 个横向块估计 $2\times 2$ 协方差阵 $\widehat{\Sigma}$（尤其相关性 $s_{\text{VD}}$）自由度很低（`df=7`），可能令权重 $w_{\text{V}}$ 抖动过大；且中等色差（$\Delta\beta_c\approx -0.15..-0.25$）处于 Hausman 检出临界区，R2 可能在局部反逊于 R1 或 B0；请 Claude 审定是否应为 R2 冻结更稳健的正则化方差下界或将其明确限定为对照备选而不与 R1 混评。
5. **同核 Helmholtz 正反演残留的“部分反演犯罪”**：尽管本轮加入了非均匀 $Q(z)$、2 档加噪、$\pm 3\%$ 速度误差与非幂律薄层，主正演引擎仍与偏移共用频域黏声 Helmholtz 离散核（未启用独立时域 4-SLS FD）；请 Claude 核查本轮 `[轻探针]` 结论边界表述是否足够克制，并明确何种条件下才允许在下一轮引入 `fd2d_visco_gpu` 跨引擎正式确认。

---

### 【本步 GitHub 必传规范与下一棒搬运清单】

1. **本步上传要求（目标仓：`https://github.com/q1754399106-sudo/work.git`，`main` 分支）**：
   - Step 0 文件：`experiments/dd_pcig_qdecouple_20261216/00_CONTEXT.md`（Commit：`step0(dd_pcig_qdecouple_20261216): add context`）
   - Step 1 文件：`experiments/dd_pcig_qdecouple_20261216/01_PROPOSAL_v1.md`（Commit：`step1(dd_pcig_qdecouple_20261216): add proposal v1 [UNVERIFIED]`）
   - 严格遵守双区隔离（**绝不触碰 `reports/`**）、独立临时稀疏克隆、提交前核验 `git status --short` 与 `git diff --cached --name-status` 零 `D`（删除）记录、严禁 `git push --force`、推后核验远端 Commit SHA 与路径（实际 Commit SHA 见本次交付回复中的《本步上传回执》）。
2. **下一棒搬运清单（给用户）**：
   - 确认本步已成功推送至 GitHub 过程区 `experiments/dd_pcig_qdecouple_20261216/` 后，请**新开一个干净的 Claude 对话**，首行写：
     ```text
     [MODE: PRE_REVIEW]
     ```
     并将本地副本（或 GitHub 原文）中的以下两份文件发给 **Claude**：
     - `experiments/dd_pcig_qdecouple_20261216/00_CONTEXT.md`
     - `experiments/dd_pcig_qdecouple_20261216/01_PROPOSAL_v1.md`
   - 若 Claude 裁决 `REVISE`，请先将 Claude 输出的 `02_REVIEW_AND_SPEC_v1.md` 上传至同一过程区，再将其与 `01_PROPOSAL_v1.md` 发回 Antigravity（新对话首行写 `[MODE: REVISE]`）；
   - 若 Claude 裁决 `APPROVE`，请先将 `02_REVIEW_AND_SPEC_v1.md` 上传至同一过程区并记下该 Commit SHA（冻结锚点），再仅将 `02_REVIEW_AND_SPEC_v1.md` 发给 **Codex** 执行。
