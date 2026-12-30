# 非平稳地震衰减下多维弱反射的可辨识性理论、相变边界与极小极大稳健反演：完整数学推导与文献定位

> **文档性质**：独立理论推导与文献查新专论（对应 `D:\Research\track_T\T115_Slepian_Minimax`）。严格区分【已有经典结论】、【本研究严格证明的新定理/推论】、【近似/局部线性化关系】与【开放限制】。

---

## 第一部分：对前期 T8–T11.2 实验矛盾与 T11.3 理论原型的独立审查

### 1.1 前期网络与固定 Tikhonov 路线（T8–T11.2）碰壁的数学物理根因

在前期实验中暴露出三个标志性反常现象：
1. **配对弱反射监督的“跷跷板效应”（T11.2）**：在 36 个独立验证构造、时空相关噪声下，$\lambda_{\mathrm{pair}} = 0.10$ 虽在 36/36 个构造上降低了目标事件 40–70 Hz 差分误差（$0.6604 \to 0.6057$），却在 **35/36 个构造上推高了无注入背景误差**（$1.0005 \to 1.0331$），并在 **33/36 个构造上导致弱层整体 SNR 退化**（$4.006 \to 3.870\text{ dB}$）。
2. **同相增益被正交失真抵消（T11.0–T11.1）**：高频恢复误差可正交分解为
   $$\frac{\|d - s\|_2^2}{\|s\|_2^2} = (1 - \alpha)^2 + \frac{\|d - \alpha s\|_2^2}{\|s\|_2^2},\qquad \alpha = \frac{\operatorname{Re}\langle s, d\rangle}{\|s\|_2^2},$$
   约 $85.4\%$ 的同相振幅偏差平方降幅被第二项正交误差（相位失真、频散时移误差与相关噪声放大）的增长所吞噬。
3. **固定物理逆算子的深部高频过放大（Viking / Volve）**：T11 采用固定参数零阶 Tikhonov 逆算子 $B_\alpha = (A_Q^\top A_Q + 0.013 I)^{-1} A_Q^\top$ 配合两步残差预条件更新 $u_{k} = x_k + 0.6 B_\alpha (y - A_Q x_k)$。其奇异值滤波因子
   $$g_0(\sigma) = \frac{\sigma}{\sigma^2 + \alpha},\qquad g_1(\sigma) = g_0(\sigma)\!\left(1 + \frac{0.6\alpha}{\sigma^2 + \alpha}\right),\qquad g_2(\sigma) = g_0(\sigma)\!\left[1 + \frac{0.6\alpha}{\sigma^2+\alpha} + \frac{0.6\alpha(\sigma^2+0.4\alpha)}{(\sigma^2+\alpha)^2}\right]$$
   在 $\alpha = 0.013$ 时，单步理论最大增益位于 $\sigma^* = \sqrt{0.013} \approx 0.1140$（峰值 $4.385$），一步更新峰值达 $5.534$（位于 $\sigma \approx 0.0882$），两步更新峰值达 $6.332$。而对于 $Q=50$、深部 $t=0.80\text{ s}$ 的 40–55 Hz 高频成分，黏弹性衰减因子恰为 $e^{-\pi f t/Q} \in [0.063, 0.134]$，**正好落在 $B_{0.013}$ 的最大噪声放大峰区**！当观测记录中深部 40–70 Hz 真实反射能量已低于时空相关噪声本底（如 Viking 合成记录中输入 40–70 Hz 谱范数已是真实参考的 $9.64$ 倍）时，$B_{0.013}$ 盲目施加约 $5\times$ 增益，必然造成 $48.60\times$ 噪声爆炸。

**根本数学原因**：根据统计反问题连续模量理论（Donoho, 1994）与近期深度学习反问题零空间幻觉不可能性定理（Gottschling, Antun, Hansen & Adcock, 2025, *SIAM Review*），当某个高频波形方向 $v$ 在白化正演算子作用下的信噪有效信息量 $\tau^2 \|W A_Q v\|_2^2 \ll 1$ 时，任何确定性映射 $\mathcal{F}$（无论线性算子还是深度神经网络）若通过配对差分损失强迫沿 $v$ 方向的局部方向导数 $\partial_v \mathcal{F} \approx A_Q^{-1} v$ 保持高增益，则由方向导数的线性性，背景相关噪声与 $Q$ 模型失配残差在同一方向上必然遭受同阶放大。

### 1.2 对 T11.3 理论原型（`T113_Evidence`）的独立逐项审查

经逐行核对 `THEORY_ZH.md`、`forward.py`、`evidence.py`、`robust.py`、`check.py` 与七份原始 CSV，我们给出客观诊断：

1. **T11.3 正确且有价值的部分**：
   - 将“整条子波事件检出”（可完全依赖低频能量通过检验，$d=4.652$，检出率 $99.65\%$）与“带外自由变化条件下 40–70 Hz 同相高频独立辨识”（$d=1.538$，检出率仅 $33.67\%$，95% 区间相对半宽 $127.5\%$）严格区分；
   - 证明了 $Q$ 误设（真值 $Q=45$ 错设为 $Q=50$）会将无高频时的误报率从 $4.90\%$ 推高至 $22.46\%$；
   - 对常 $Q \in [45,55]$ 区间给出了基于传播因子对 $r=1/Q$ 二阶导数上界的线性插值余项严格控制。

2. **T11.3 存在的四项根本局限与非原创重叠风险**：
   - **文献重叠风险**：已知 $Q$ 下的投影有效信息量 $\mathcal{I} = g^\top (I - BB^\dagger)g$ 在数学上等同于经典**匹配子空间检测 / 斜投影算子**（Scharf & Friedlander, 1994, *IEEE TSP*）以及高斯线性模型中的半参数有效 Fisher 信息（Bickel et al., 1993）；若仅将其用于单一已知地震模板标量检测，原创性不足以支撑高水平反演理论论文。
   - **正演算子量化顺序与硬切频带非局部伪影**：`forward.py` 采用输出时间索引的左量化伪微分形式 $(A_Q^{\mathrm{out}} x)(t_i) = \int H(t_i,\omega)\hat{x}(\omega)e^{i\omega t_i}\frac{d\omega}{2\pi}$，不同于物理反射脉冲按自身传播走时 $\tau_j$ 衰减的右量化非平稳褶积 $(A_Q^{\mathrm{in}} x)(t_i) = \sum_j x(\tau_j)\int H(\tau_j,\omega)e^{i\omega(t_i-\tau_j)}\frac{d\omega}{2\pi}$（Margrave, 1998）。尤其 `evidence.py` 用 501 点整道矩形硬截断 DFT 定义 $h = P_{40\text{--}70} w$，产生贯穿整道 $[0,1\text{ s}]$ 的 $\operatorname{sinc}$ 振铃尾波（在 $t < 0.68\text{ s}$ 的早到非目标区仍残留 **$17.92\%$** 的波形范数！），与非平稳 $A_Q$ 不可交换。
   - **稳健置信区间优化的次优人工等式约束与松弛分位数界**：`robust.py` 在连续 $Q \in [45,55]$ 优化中硬性施加标称点无偏等式约束 $X_{50}^\top u = c$，并用三角不等式 $b(u) + 1.96\|u\|_2$ 构造半宽，导致在主算例（`space`, $0.8\text{ s}$, 16 道）得到置信半宽 **$0.4073 > 0.30$**（甚至不如恒输出 $0$ 的平凡先验估计器 $u=0$！），且无法回答“究竟是估计器设计次优，还是所有方法均存在不可逾越的信息相变下界”，更未涵盖非平稳薄互层时变 $Q(t)$。
   - **停留在单参数诊断，未能与多维波形/二维剖面衰减反演算法统一**：无法处理未知到时 $\tau_0$、未知倾角 $p$、未知子波相位 $\phi$ 与多维局部高频波形自由度，也未给出二维剖面反演方法。

---

## 第二部分：系统性文献查新与原创性定位（核验真实文献与 DOI）

围绕任务一所列 14 个研究方向，系统核验核心文献如下：

### 2.1 黏弹性地震衰减物理、非平稳滤波与稀疏/贝叶斯反演
1. **Kjartansson, E. (1979)**. Constant Q-wave propagation and attenuation. *Journal of Geophysical Research: Solid Earth*, 84(B9), 4737–4748. DOI: `10.1029/JB084iB09p04737`.（严格因果幂律常 $Q$ 频散传播本构基础）
2. **Widess, M. B. (1973)**. How thin is a thin bed? *Geophysics*, 38(6), 1176–1180. DOI: `10.1190/1.1440403`.（薄层干涉极限 $\lambda_b/8$ 与振幅—厚度导数混淆的经典物理源头）
3. **Margrave, G. F. (1998)**. Theory of nonstationary linear filtering in the Fourier domain, with application to time-variant filtering. *Geophysics*, 63(1), 244–259. DOI: `10.1190/1.1444318`.（严格区分输入走时参数化的“非平稳褶积”与输出时间参数化的“时变滤波”）
4. **Wang, Y. (2002)**. A stable and efficient approach of inverse Q filtering. *Geophysics*, 67(2), 657–663. DOI: `10.1190/1.1468627`；以及 **Wang, Y. (2006)**, Inverse Q-filter for seismic resolution enhancement, *Geophysics*, 71(3), V51–V60, DOI: `10.1190/1.2198181`.（精确相位频散补偿 + 稳定化振幅增益上限控制基线，但缺乏背景干扰可替代性与统计误报/置信覆盖保证）
5. **Margrave, G. F., Lamoureux, M. P., & Hansen, R. D. (2011)**. Gabor deconvolution: Estimating reflectivity by nonstationary deconvolution of seismic data. *Geophysics*, 76(3), W15–W30. DOI: `10.1190/1.3560167`.（时频 Gabor 分解框架）
6. **Braga, I. L. S., & Moraes, F. S. (2013)**. High-resolution gathers by inverse Q filtering in the wavelet domain. *Geophysics*, 78(2), V53–V61. DOI: `10.1190/geo2011-0508.1`.（小波域正则化逆 $Q$ 反演）
7. **王本锋, 陈小宏, 李景叶, 陈增保, 刘国昌 (2014)**. 基于反演的稳定高效衰减补偿方法. *地球物理学报*, 57(4), 1265–1274. DOI: `10.6038/cjg20140423`.（将正演 $Q$ 矩阵纳入正则化反演框架的中文代表性工作）
8. **Yuan, S., Wang, S., Ma, M., Ji, Y., & Deng, L. (2017)**. Sparse Bayesian learning-based time-variant deconvolution. *IEEE Transactions on Geoscience and Remote Sensing*, 55(11), 6182–6194. DOI: `10.1109/TGRS.2017.2722223`.（稀疏贝叶斯时变反褶积，依赖稀疏先验假设，后验方差不具备算子误设下的频率覆盖保证）
9. **Aghamiry, H. S., & Gholami, A. (2018)**. Interval-Q estimation and compensation: An adaptive dictionary-learning approach. *Geophysics*, 83(4), V233–V242. DOI: `10.1190/geo2017-0001.1`.
10. **Cheng, L., Chen, M., Zhang, Z., Liao, J., Xu, C., & Li, A. (2025)**. Q-estimation and compensation for attenuated seismic data with the scanning-Q nonstationary sparse inversion method. *Geophysics*, 90(2). DOI: `10.1190/geo2024-0746.1`.（最新扫描 $Q$ 非平稳稀疏反演：选取单一最优扫描 $Q$ 点估计，未对全部数据相容 $Q$ 轨迹构造统一有效置信界或不可恢复下界）

### 2.2 地球物理分辨率、统计逆问题、最优恢复与严格界
11. **Backus, G., & Gilbert, F. (1968)**. The Resolving Power of Gross Earth Data. *Geophysical Journal of the Royal Astronomical Society* (GJI), 16(2), 169–205. DOI: `10.1111/j.1365-246X.1968.tb00216.x`.（局部平均核展宽与方差折衷）
12. **Slepian, D. (1978)**. Prolate spheroidal wave functions, Fourier analysis, and uncertainty — V: The discrete case. *The Bell System Technical Journal*, 57(5), 1371–1430. DOI: `10.1002/j.1538-7305.1978.tb02104.x`.（有限时窗与有限频带联合能量集中最优正交基 DPSS 及 $2TW$ 自由度定理）
13. **Stark, P. B. (1992)**. Inference in infinite-dimensional inverse problems: Discretization and duality. *Journal of Geophysical Research: Solid Earth*, 97(B10), 14055–14082. DOI: `10.1029/92JB00739`.（严格界对偶规划与离散化误差控制）
14. **Donoho, D. L. (1994)**. Statistical Estimation and Optimal Recovery. *The Annals of Statistics*, 22(1), 238–270. DOI: `10.1214/aos/1176325367`.（凸对称先验集上线性泛函极小极大估计风险、仿射置信区间与连续模量 $\omega(\varepsilon)$ 的精确对偶等价定理）
15. **Tenorio, L. (2001)**. Statistical Regularization of Inverse Problems. *SIAM Review*, 43(2), 347–366. DOI: `10.1137/S0036144500358232`.
16. **Cai, T. T., & Low, M. G. (2004)**. An adaptation theory for nonparametric confidence intervals. *The Annals of Statistics*, 32(5), 1805–1840. DOI: `10.1214/009053604000000049`.（非参数置信区间期望长度的两点/多点总变差通用下界）
17. **Cavalier, L. (2008)**. Nonparametric statistical inverse problems. *Inverse Problems*, 24(3), 034004. DOI: `10.1088/0266-5611/24/3/034004`.（奇异值谱块状 Stein 收缩的极小极大自适应性）
18. **Armstrong, T. B., & Kolesár, M. (2018)**. Optimal inference in a class of regression models. *Econometrica*, 86(2), 655–683. DOI: `10.3982/ECTA14434`.（有偏估计量使用偏移正态精确分位数 $\operatorname{cv}_{1-\alpha}(b/\sigma)$ 达到固定长度仿射置信区间极小极大最优）
19. **Stanley, M., Batlle, P., Patil, P., Owhadi, H., & Kuusela, M. (2025)**. Confidence Intervals for Functionals in Constrained Inverse Problems via Data-Adaptive Sampling-Based Calibration. *SIAM/ASA Journal on Uncertainty Quantification*. DOI: `10.1137/25M1789056`（预印本 Batlle et al., 2023, `arXiv:2310.02461`，否证约束反问题似然比简单 $\chi^2_1$ 校准的 Burrus 猜想）。

### 2.3 匹配子空间、半参数有效信息、算子误差稳健反演与深度学习幻觉
20. **Scharf, L. L., & Friedlander, B. (1994)**. Matched subspace detectors. *IEEE Transactions on Signal Processing*, 42(8), 2146–2157. DOI: `10.1109/78.301849`.
21. **Bickel, P. J., Klaassen, C. A. J., Ritov, Y., & Wellner, J. A. (1993/1998)**. *Efficient and Adaptive Estimation for Semiparametric Models*. Springer, ISBN `978-0-387-98473-5`；及 **Chernozhukov, V. et al. (2018)**, Double/debiased machine learning for treatment and structural parameters, *The Econometrics Journal*, 21(1), C1–C68, DOI: `10.1111/ectj.12097`.（干扰切空间正交投影与 Neyman 正交化）
22. **Arridge, S. R., Kaipio, J. P., Kolehmainen, V., Schweiger, M., Somersalo, E., Tarvainen, T., & Vauhkonen, M. (2006)**. Approximation errors and model reduction with an application in optical diffusion tomography. *Inverse Problems*, 22(1), 175–195. DOI: `10.1088/0266-5611/22/1/010`；及 **Hoffmann, M., & Reiß, M. (2008)**, Nonlinear estimation for linear inverse problems with error in the operator, *The Annals of Statistics*, 36(1), 310–336, DOI: `10.1214/009053607000000721`.
23. **Bekri, Y., Juditsky, A., & Nemirovski, A. (2025)**. Robust Signal Recovery Under Uncertain-but-Bounded Perturbations in Observation Matrix. *Journal of Optimization Theory and Applications*. DOI: `10.1007/s10957-025-02666-9`.（有界矩阵扰动下多面体/椭球类上的极小极大近优线性恢复通用优化理论）
24. **Antun, V., Renna, F., Poon, C., Adcock, B., & Hansen, A. C. (2020)**. On instabilities of deep learning in image reconstruction and the potential costs of AI. *PNAS*, 117(48), 30088–30095. DOI: `10.1073/pnas.2003319117`；**Bhadra, S., Kelkar, V. A., Brooks, F. J., & Anastasio, M. A. (2021)**, On Hallucinations in Tomographic Image Reconstruction, *IEEE TMI*, 40(11), 3249–3260, DOI: `10.1109/TMI.2021.3077857`；**Gottschling, N. M., Antun, V., Hansen, A. C., & Adcock, B. (2025)**, The Troublesome Kernel: On Hallucinations, No Free Lunches, and the Accuracy-Stability Tradeoff in Inverse Problems, *SIAM Review*, 67(1), DOI: `10.1137/23M1568739`.

### 2.4 查新结论：哪里没有原创性，哪里具有真正的学术创新空间？
- **不具备原创性的表述**：不能将“线性高斯模型下投影掉背景子空间求残差能量 $g^\top P_\perp g$”包装为新统计理论（实为 Scharf & Friedlander 1994 与半参数有效信息有限维特例）；也不能将“固定权重加最坏偏差上界”简单称为新最优恢复理论（已涵盖于 Donoho 1994 与 Bekri et al. 2025）。
- **真正具备高学术价值的理论空白与本研究原创突破点**：
  1. **黏弹性频散传播物理与局部时频—倾角多维可辨识谱的定量耦合**：将局部 Slepian（DPSS）严格限时高频子空间与黏弹性衰减—频散物理耦合，导出含**线性薄层/带外干扰**与**非线性运动学—衰减物理干扰 $\eta=(1/Q,\tau_0,p,\phi_w)$** 的三阶 Schur 补有效信息谱退化定律，定量揭示频散相位漂移与未知到时/相位的代数共线性如何坍缩高频正交自由度，并导出不依赖人为设定的**内生最高可恢复频率边界 $f_{\max}(t,Q,N_x,\Sigma,\Delta\tau)$**；
  2. **解决 T11.3 悬而未决的“连续 $Q$ 置信区间超越先验界”难题并证明精确相变定理与薄互层等价界**：证明偏移正态分位透视函数 $\Psi_{1-\alpha}(b,\sigma) = \sigma\operatorname{cv}_{1-\alpha}(b/\sigma)$ 的全局严格凸性，去掉 T11.3 强迫标称点无偏 $X_{Q_0}^\top u = c$ 的次优约束，导出数据能否收窄先验盒的**充要相变判据 $\Gamma^*(\mathcal{Q},M) > z_{1-\alpha}$**，配合非凸算子连续模量给出任意非线性区间的通用下界；进一步利用路径积分一阶泰勒项恒消去与 Popoviciu 方差不等式，首次给出**无需任何光滑性假设、覆盖任意不连续薄互层时变 $Q(t)$ 的二阶幂律频散余项严格解析上界**；
  3. **将可辨识性判据与二维剖面稳健反演算法严格统一（S3M-Inv）**：建立白化精确黏弹性奇异谱—断层安全 Slepian 倾角子空间—精确算子不确定性极小极大阻尼 $(1+\kappa_{Q,k}^2)^{-1}$ 统一反演框架，无需加载任何神经网络权重，从根源上消除深部高频相关噪声爆炸并保留复杂断层边界。

---

## 第三部分：三条候选数学物理研究路线的统一标准评估与优势/限制对称对比

| 评价维度 | 路线一（主推）：Slepian–Schur 可辨识子空间与偏差感知极小极大波形反演（S3M-Inv） | 路线二：严格界（Strict Bounds）约束检验反演与对偶集合值推断（沿 Stark 1992; Stanley et al. 2025） | 路线三：分层贝叶斯算子近似误差（BAE）与零空间正交学习先验（沿 Arridge et al. 2006; Gottschling et al. 2025） |
| --- | --- | --- | --- |
| **数学深度** | **高**：融合 DPSS 时频局域谱、半参数 Schur 有效信息矩阵、偏移正态透视凸分析、薄互层 Popoviciu 积分余项与 $2^K$ 正交特征模态 MMSE 精确下界 | **高**：无限维/受限凸集上的双层非凸—凸极值对偶理论与自适应蒙特卡洛分位数校准 | **中高**：高斯随机算子误差协方差边缘化与测量子空间/零空间算子投影 |
| **原创性** | **高**：提出算子稳健信噪增益相变判据 $\Gamma^*\gtrless z_{1-\alpha}$、任意不连续薄互层 $Q(t)$ 频散余项定理，并将局部可辨识度直接转化为二维断层安全反演算子 | **中**：主要将 Stanley et al. (2025) 线性算子约束检验反演推广至参数化 $Q$ 族，通用理论框架已有近期文献覆盖 | **中**：BAE 在光学层析与地球物理已有先例，零空间分解已有医学成像文献（Bhadra et al. 2021） |
| **物理意义** | **极明确**：每一模态的收缩权重 $w_k^* \in [0,1)$ 直接度量“观测数据支撑占比”，$1-w_k^*$ 度量“先验依赖度”，$\kappa_{Q,k}^2$ 度量黏弹性频散—衰减失配风险 | **明确**：直接融入反射率稀疏 $\ell_1$ 或极性物理约束，区间空集自动指示 $Q$ 模型族与观测不相容 | **较明确**：$\Sigma_n + \Sigma_e$ 直观压制深部高频算子失配方向增益 |
| **可实现性与计算效率** | **极高**：基于 $501\times 501$ 精确白化 SVD 与局部 Slepian–FFT，单幅二维地震剖面 CPU 耗时 $<0.05\text{ s}$，全局凸优化无局部极小陷阱 | **低**：对每个时空点、每个目标泛函值均需求解非凸 $Q$ 外层扫描 + 内层约束 QP + 采样校准，难以扩展至整幅二维剖面重建 | **中**：需构造庞大合成训练集训练零空间网络并标定随机 $Q(t)$ 先验协方差 |
| **发表潜力** | **高**（适合 *Geophysics*、*Geophysical Journal International* 或 *Inverse Problems* 方法与理论长文） | **中高**（适合小规模局部储层不确定性量化专题论文） | **中高**（适合计算地球物理机器学习方向，但纯数学定理深度弱于路线一） |
| **核心优势** | ① 严格闭合定理证明链（含上界、通用非线性下界与相变充要条件）；② 彻底修复 T11.3 置信半宽超越先验界缺陷并覆盖任意薄互层时变 $Q(t)$；③ 直接生成零幻觉二维反演剖面与数据支撑置信图 | ① 在真实稀疏孤立脉冲且邻层分离良好时，非线性约束检验区间可严窄于最优线性估计器；② 天然产生非对称上下界 | ① 能利用深度生成先验在零空间内提供视觉连续的地质纹理候选集；② 易于与前期 T10/T11 管线衔接 |
| **关键限制与代价** | ① 严格频率覆盖保证依赖物理幅度先验上界 $M$ 与噪声协方差结构（实测盲估协方差下退化为近似覆盖）；② 对超出半周期的大时移周跳（Cycle-Skipping），局部 Schur 补仅刻画切空间，需结合多候选包络 | ① 计算代价高出 3–4 个数量级；② 仅输出逐点上下界包络，不能直接合成满足横向相位连续性的重建波形剖面 | ① 算子误差 $(A_Q-A_{Q_0})x$ 与待求反射 $x$ 乘性耦合且非高斯，高斯 BAE 近似在弱异常处存在系统偏差；② 分布外地质构造上无法提供最坏覆盖保证 |

---

## 第四部分：核心定理体系与严格数学证明（T11.5）

### 定理 1（非平稳黏弹性算子左/右量化交换子界与局部 Slepian 子空间无尾波局域化）

- **前提假设与定义**：
  设离散时间网格 $t_i = i\Delta t$（$i=0,\dots,N_t-1$），非平稳品质因子轨迹满足 $0 < Q_{\min} \le Q(s) \le Q_{\max} < \infty$，累积复衰减指数为
  $$\Lambda(t,\omega) = \int_0^t \left[\frac{\omega}{2Q(s)}\!\left(\frac{\omega}{\omega_r}\right)^{\gamma(s)} - i\omega\!\left(\left(\frac{\omega}{\omega_r}\right)^{\gamma(s)} - 1\right)\right]ds,\qquad \gamma(s)=\frac{1}{\pi Q(s)},\quad H(t,\omega)=e^{-\Lambda(t,\omega)}.$$
  定义输出端左量化算子 $(A_Q^{\mathrm{out}} x)(t_i) = \frac{1}{N_{\mathrm{fft}}}\sum_k H(t_i,\omega_k)\hat{x}(\omega_k)e^{i\omega_k t_i}$ 与输入端右量化（物理反射路径非平稳褶积）算子 $(A_Q^{\mathrm{in}} x)(t_i) = \sum_{j} x(\tau_j)\frac{1}{N_{\mathrm{fft}}}\sum_k H(\tau_j,\omega_k)e^{i\omega_k(t_i-\tau_j)}$。设局部观测截窗算子 $S$ 支撑于 $\mathcal{T}_{\mathrm{obs}} = [\tau_0 - \Delta T_{\mathrm{obs}}, \tau_0 + \Delta T_{\mathrm{obs}}]$。
- **定理陈述**：
  1. 对任意时间支撑严格包含于 $\mathcal{T}_0 = [\tau_0 - \Delta T, \tau_0 + \Delta T]$ 且频谱支撑于 $|\omega|\le \omega_{\max}$（$\omega_{\max}\le \omega_r$）的局域波形 $x$，两算子在局部观测窗内的偏差满足
     $$\|S(A_Q^{\mathrm{out}} - A_Q^{\mathrm{in}})x\|_2 \le (\Delta T + \Delta T_{\mathrm{obs}})\,\frac{\omega_{\max}}{Q_{\min}}\sqrt{\frac{1}{4} + p_{\max}^2}\,\sqrt{M_{\mathrm{obs}}}\,\|x\|_2,$$
     其中 $p_{\max} = \frac{1}{\pi}|\ln(\omega_{\min}/\omega_r)|$，$M_{\mathrm{obs}} = |\operatorname{supp}(S)|$。
  2. 反之，若取整道硬截断矩形频带投影 $x_{\mathrm{brick}} = P_{[f_1,f_2]} w$，其时域包络按 $|t-\tau_0|^{-1}$ 慢衰减并在早到区 $\tau_j \ll \tau_0$ 具有非零能量，该处 $|H(\tau_j,\omega)| \gg |H(\tau_0,\omega)|$，导致非物理早到频谱泄漏；而采用支撑于 $\mathcal{T}_0$（长度 $M_t = 2L+1$）的离散长球波函数（DPSS / Slepian）调制基 $G_{\mathrm{HF}} = \Phi_x \otimes \Psi_{\mathrm{HF}}$，其窗外早到尾波能量恒等于 **$0$**，且前 $K_t \approx 2 M_t \Delta t (f_2 - f_1)$ 个时间模态在 $[f_1,f_2]$ 内的谱集中度满足 $\lambda_m \in (1-\varepsilon, 1)$。
- **证明过程**：
  对任意 $t_i \in \mathcal{T}_{\mathrm{obs}}$ 与 $\tau_j \in \mathcal{T}_0$，有 $|t_i - \tau_j| \le \Delta T + \Delta T_{\mathrm{obs}}$。对 $t \mapsto H(t,\omega_k)$ 在 $[\tau_j, t_i]$ 上应用复值积分中值不等式：由于 $\operatorname{Re}\Lambda(t,\omega_k) \ge 0$（故 $|H(t,\omega_k)|\le 1$），且对 $0 < \omega_k \le \omega_r$ 有 $(\omega_k/\omega_r)^{\gamma(s)} \le 1$，故
  $$|\partial_t H(t,\omega_k)| = |\partial_t \Lambda(t,\omega_k)|\,|H(t,\omega_k)| \le \frac{\omega_k}{Q(t)}\sqrt{\frac{1}{4} + \left(\frac{\pi Q(t)[(\omega_k/\omega_r)^{\gamma(t)}-1]}{\pi}\right)^2}.$$
  利用对 $u = \gamma \ln(\omega_k/\omega_r) \le 0$ 成立的初等不等式 $|e^u - 1| \le |u|$，得 $Q(t)|(\omega_k/\omega_r)^{\gamma(t)}-1| \le \frac{1}{\pi}|\ln(\omega_k/\omega_r)| \le p_{\max}$，从而 $|H(t_i,\omega_k) - H(\tau_j,\omega_k)| \le |t_i - \tau_j|\frac{\omega_{\max}}{Q_{\min}}\sqrt{1/4 + p_{\max}^2}$。代入 $(A_Q^{\mathrm{out}} - A_Q^{\mathrm{in}})x$ 的离散 Fourier 表达式并对 $\hat{x}$ 用 Parseval 等式及 Cauchy–Schwarz 不等式即得上式。DPSS 严格时限性与谱集中度最大化性质由 Slepian (1978) 特征方程直接保证。证毕。
- **适用范围、失效条件与文献区别**：适用于频带下界远离零频（$\omega_{\min}>0$）的局部波包；当窗口长度 $M_t\Delta t$ 小于半个高频周期（$2 M_t\Delta t (f_2-f_1) < 1$）时时间—频率不确定性原理导致 $\lambda_1$ 显著下降。本定理明确量化并修正了 `T11.3` 硬切 DFT 与左量化算子混用带来的尾波泄漏。

---

### 定理 2（含线性背景与非线性物理干扰的三阶 Schur 补有效信息矩阵与单调退化定律）

- **前提假设与定义**：
  设白化观测模型为 $z = f(\alpha,\beta,\eta) + \varepsilon$，$\varepsilon \sim \mathcal{N}(0, I_m)$，其中 $\alpha \in \mathbb{R}^K$ 为标准正交局部高频 Slepian–Dip 波形系数（$G_{\mathrm{HF}}^\top G_{\mathrm{HF}} = I_K$），$\beta \in \mathbb{R}^p$ 为线性干扰系数（局部低频子空间 $G_{\mathrm{LF}}$ 及邻近薄层反射），$\eta \in \mathbb{R}^q$ 为非线性物理干扰参数（如 $1/Q$、到时偏移 $\delta\tau_0$、倾角误差 $\delta p$、背景子波相位 $\delta\phi$）。设 $f$ 在真值 $\theta_0 = (\alpha_0,\beta_0,\eta_0)$ 的邻域内一阶连续可微，记 $\tilde{G} = \partial_\alpha f(\theta_0) \in \mathbb{R}^{m\times K}$，$\tilde{B} = \partial_\beta f(\theta_0) \in \mathbb{R}^{m\times p}$，$J_\eta = \partial_\eta f(\theta_0) \in \mathbb{R}^{m\times q}$，且增广干扰矩阵 $J_{\mathrm{nuis}} = [\tilde{B}, J_\eta]$ 在 $\theta_0$ 邻域内保持常秩。
- **定理陈述**：
  1. **三阶 Schur 补分解**：关于多维高频波形 $\alpha$ 的局部有效 Fisher 信息矩阵为
     $$\mathcal{I}_{\mathrm{eff}}(\theta_0) = \tilde{G}^\top \!\big(I_m - J_{\mathrm{nuis}} J_{\mathrm{nuis}}^\dagger\big)\tilde{G} = \underbrace{\tilde{G}^\top \tilde{G}}_{\mathcal{I}_{\mathrm{raw}}} - \underbrace{\tilde{G}^\top P_{\tilde{B}} \tilde{G}}_{\Delta\mathcal{I}_{\mathrm{bg}}} - \underbrace{\tilde{G}^\top P_{\perp,\tilde{B}} J_\eta \big(J_\eta^\top P_{\perp,\tilde{B}} J_\eta\big)^\dagger J_\eta^\top P_{\perp,\tilde{B}} \tilde{G}}_{\Delta\mathcal{I}_\eta}.$$
  2. **Loewner 偏序与特征值单调退化**：$0 \preceq \mathcal{I}_{\mathrm{eff}}(\theta_0) \preceq \mathcal{I}_{\mathrm{bg}} \preceq \mathcal{I}_{\mathrm{raw}}$（其中 $\mathcal{I}_{\mathrm{bg}} = \tilde{G}^\top P_{\perp,\tilde{B}}\tilde{G}$），故按降序排列的各阶特征值满足 $0 \le \mu_k(\mathcal{I}_{\mathrm{eff}}) \le \mu_k(\mathcal{I}_{\mathrm{bg}}) \le \mu_k(\mathcal{I}_{\mathrm{raw}})$（$\forall k=1,\dots,K$）。
  3. **局部可辨识充要条件与多维波形方差下界**：在常秩正则条件下，$\alpha$ 在 $\theta_0$ 处局部一阶可辨识当且仅当 $\mu_K(\mathcal{I}_{\mathrm{eff}}(\theta_0)) > 0$；此时对任意在 $\theta_0$ 邻域满足无偏条件 $\mathbb{E}_\theta[\hat{\alpha}(z)] = \alpha$ 的有限方差估计器，重建高频波形 $\hat{x}_{\mathrm{HF}} = G_{\mathrm{HF}}\hat{\alpha}$ 满足
     $$\operatorname{Cov}_{\theta_0}(\hat{\alpha}) \succeq \mathcal{I}_{\mathrm{eff}}(\theta_0)^{-1},\qquad \mathbb{E}_{\theta_0}\|\hat{x}_{\mathrm{HF}} - x_{\mathrm{HF}}\|_2^2 \ge \sum_{k=1}^K \frac{1}{\mu_k(\mathcal{I}_{\mathrm{eff}}(\theta_0))}.$$
  4. **有效可辨识波形维数与数据支撑度**：在各向同性波形能量尺度 $\tau^2$ 下，$d_{\mathrm{eff}}(\tau^2) = \sum_{k=1}^K \frac{\tau^2\mu_k}{1+\tau^2\mu_k} \in [0,K)$，其中 $w_k = \frac{\tau^2\mu_k}{1+\tau^2\mu_k}$ 为第 $k$ 个高频本征波形的数据支撑占比，$1-w_k$ 为先验依赖占比。
- **证明过程**：
  高斯白化观测 $z \sim \mathcal{N}(f(\theta), I_m)$ 在 $\theta_0$ 处的全参数 Fisher 信息矩阵为 $\mathcal{I}_{\mathrm{full}} = J^\top J$，$J = [\tilde{G}, J_{\mathrm{nuis}}]$。对分块列空间应用正交投影直和分解：因 $\operatorname{col}([\tilde{B}, J_\eta]) = \operatorname{col}(\tilde{B}) \oplus \operatorname{col}(P_{\perp,\tilde{B}} J_\eta)$ 且两子空间正交，故正交投影算子满足 $P_{[\tilde{B}, J_\eta]} = P_{\tilde{B}} + P_{\perp,\tilde{B}} J_\eta (J_\eta^\top P_{\perp,\tilde{B}} J_\eta)^\dagger J_\eta^\top P_{\perp,\tilde{B}}$。用 $I_m - P_{[\tilde{B}, J_\eta]}$ 左右乘 $\tilde{G}^\top, \tilde{G}$ 即得第 1 式。因 $\Delta\mathcal{I}_{\mathrm{bg}} \succeq 0$ 且 $\Delta\mathcal{I}_\eta \succeq 0$，Loewner 序与 Weyl 特征值单调不等式直接成立。当 $\mu_K(\mathcal{I}_{\mathrm{eff}}) > 0$ 时，对无偏估计恒等式 $\int \hat{\alpha}(z) \mathcal{N}(z; f(\theta), I_m)dz = \alpha$ 在 $\theta_0$ 处求梯度得 $\operatorname{Cov}_{\theta_0}(\hat{\alpha}, J^\top(z-f(\theta_0))) = [I_K, 0_{K\times(p+q)}]$；任取满足 $J_{\mathrm{nuis}}^\top U = 0$ 的矩阵 $U = P_{\perp, J_{\mathrm{nuis}}}\tilde{G}\mathcal{I}_{\mathrm{eff}}^{-1}$，则 $\operatorname{Cov}_{\theta_0}(\hat{\alpha}, U^\top \varepsilon) = I_K$，对增广随机向量 $(\hat{\alpha}-\alpha_0, U^\top\varepsilon)$ 应用分块协方差半正定性即得 $\operatorname{Cov}_{\theta_0}(\hat{\alpha}) \succeq (U^\top U)^{-1} = \mathcal{I}_{\mathrm{eff}}^{-1}$。由 $G_{\mathrm{HF}}^\top G_{\mathrm{HF}} = I_K$ 取迹即得波形 MSE 下界。证毕。
- **适用范围与失效条件**：本定理刻画**局部一阶切空间可辨识性**；当干扰矩阵在 $\theta_0$ 发生秩跳变（奇异点）或存在大位移非线性多模态混淆时，局部满秩不能推出全局可恢复（见下方命题 1）。

### 命题 1（局部 Jacobian 严格满秩但全局周跳不可辨识的显式地震反例）
- **构造与验证**：在 $0.80\text{ s}$、16 道、$Q=50$、相关噪声下，取 $K=2$ 的 55 Hz 局部 Slepian 高频脉冲与局部低频背景及未知到时 $\tau_0$。在真值 $\theta_0$（$\alpha_0 = (0.16, 0)^\top$）处，全参数局部 Jacobian $J(\theta_0) \in \mathbb{R}^{1616\times 10}$ **严格列满秩**（秩为 $10$，最小奇异值 $\sigma_{\min} = 1.947 > 0$）。然而构造全局替代状态 $\theta_1$：将到时平移半个高频周期 $\Delta\tau = \frac{1}{2\times 55\text{ Hz}} \approx 9.09\text{ ms}$，同时将高频系数极性完全反转 $\alpha_1 = (-0.16, 0)^\top$ 并重拟合低频干扰 $\beta_1$，白化数据均值距离仅为 $\delta = \|f(\theta_1)-f(\theta_0)\|_2 = 1.5721$，导致**包括任意非线性神经网络在内的任何判别器在 $\{\theta_0,\theta_1\}$ 上的最小平均误判概率高达 $\Phi(-\delta/2) = 21.59\%$**！这严格证明了局部有效信息矩阵满秩只是全局可恢复的必要非充分条件。

---

### 定理 3（正交特征模态 $2^K$ 超立方体多维波形极小极大风险精确下界定理）

- **前提假设与定义**：
  在给定 $\eta_0$ 的线性模型 $z = \tilde{G}\alpha + \tilde{B}\beta + \varepsilon$（$\varepsilon\sim\mathcal{N}(0,I_m)$）中，设 $\mathcal{I}_{\mathrm{bg}} = \tilde{G}^\top P_{\perp,\tilde{B}}\tilde{G} = V\operatorname{diag}(\mu_1,\dots,\mu_K)V^\top$（$V=[v_1,\dots,v_K]$ 正交），参数允许集为有界物理盒 $\Theta_M = \{(\alpha,\beta): |v_k^\top\alpha|\le M_{\alpha,k},\; |\beta_j - \beta_{0,j}|\le M_{\beta,j}\}$。定义认证超立方体半宽
  $$\bar{M}_k = \min\!\left(M_{\alpha,k},\; \min_{j:\,|(\tilde{B}^\dagger\tilde{G}v_k)_j|>0} \frac{M_{\beta,j}}{K\,|(\tilde{B}^\dagger\tilde{G}v_k)_j|}\right),\qquad k=1,\dots,K.$$
- **定理陈述**：
  对**任意**可测波形重建算法 $\hat{x}_{\mathrm{HF}}(z) = G_{\mathrm{HF}}\hat{\alpha}(z)$（含任意深度神经网络、稀疏 $\ell_1$ 解码器或生成扩散模型），其在 $\Theta_M$ 上的最坏均方波形误差满足无常数损失的精确下界：
  $$\sup_{(\alpha,\beta)\in\Theta_M} \mathbb{E}_{\alpha,\beta}\|\hat{x}_{\mathrm{HF}}(z) - x_{\mathrm{HF}}\|_2^2 \ge \sum_{k=1}^K \bar{M}_k^2\,\operatorname{mmse}_{\mathrm{bin}}\!\big(\bar{M}_k\sqrt{\mu_k}\big),$$
  其中 $\operatorname{mmse}_{\mathrm{bin}}(s) = 1 - \mathbb{E}_{Z\sim\mathcal{N}(0,1)}[\tanh(s^2 + sZ)] \in (0,1]$。特别地，对任意满足 $\bar{M}_k\sqrt{\mu_k} \ll 1$ 的深部弱高频模态，相对均方误差下界满足 $\operatorname{mmse}_{\mathrm{bin}}(\bar{M}_k\sqrt{\mu_k}) = 1 - \bar{M}_k^2\mu_k + O(\bar{M}_k^4\mu_k^2)$；若算法在零高频负对照（$\alpha=0$）下在该模态输出平均能量 $E_{0,k}$，则其在该模态的最坏风险至少为 $\max\!\big(E_{0,k},\, \bar{M}_k^2\operatorname{mmse}_{\mathrm{bin}}(\bar{M}_k\sqrt{\mu_k})\big)$。
- **证明过程**：
  令 $\tilde{v}_k = P_{\perp,\tilde{B}}\tilde{G}v_k$，则白化观测空间内积满足
  $$\tilde{v}_j^\top \tilde{v}_k = v_j^\top \tilde{G}^\top P_{\perp,\tilde{B}}^2 \tilde{G} v_k = v_j^\top \mathcal{I}_{\mathrm{bg}} v_k = \mu_k \delta_{jk},$$
  即 $K$ 个斜投影特征波形方向在白化数据空间**严格两两正交**！对每个顶点符号向量 $\xi \in \{-1,+1\}^K$，构造参数对 $\alpha(\xi) = \sum_{k=1}^K \xi_k \bar{M}_k v_k$，$\beta(\xi) = \beta_0 - \tilde{B}^\dagger\tilde{G}\alpha(\xi)$。由三角不等式与 $\bar{M}_k$ 定义，对每一 $j$ 有 $|\beta_j(\xi) - \beta_{0,j}| \le \sum_{k=1}^K \bar{M}_k |(\tilde{B}^\dagger\tilde{G}v_k)_j| \le M_{\beta,j}$，故全部 $2^K$ 个见证模型严格属于 $\Theta_M$！且其白化观测均值为 $\mu(\xi) = \tilde{B}\beta_0 + \sum_{k=1}^K \xi_k \bar{M}_k \tilde{v}_k$。在 $\xi \sim \operatorname{Unif}(\{-1,+1\}^K)$ 等先验下，极小极大风险不小于平均 Bayes 风险；因 $\{\tilde{v}_k\}$ 两两正交且高斯白噪声各正交方向统计独立，$K$ 维后验分布精确分解为 $K$ 个独立一维二元高斯信道 $Y_k = \frac{\tilde{v}_k^\top(z-\tilde{B}\beta_0)}{\sqrt{\mu_k}} = (\bar{M}_k\sqrt{\mu_k})\xi_k + Z_k$（$Z_k \stackrel{\mathrm{i.i.d.}}{\sim}\mathcal{N}(0,1)$）的乘积！一维 Bayes 最优估计器为 $\hat{\alpha}_k^* = \bar{M}_k \tanh(\bar{M}_k\sqrt{\mu_k} Y_k)$，其最小均方误差恰为 $\bar{M}_k^2(1 - \mathbb{E}[\tanh^2(\bar{M}_k\sqrt{\mu_k}Y_k)]) = \bar{M}_k^2(1 - \mathbb{E}_Z[\tanh(\bar{M}_k^2\mu_k + \bar{M}_k\sqrt{\mu_k}Z)])$（Guo et al., 2011 恒等式）。对 $k=1,\dots,K$ 求和并由 $G_{\mathrm{HF}}, V$ 的正交性即得证。
- **与已有定理区别**：不同于通用 Assouad 引理含松散常数因子（如 $1/4$ 或 $1/16$），本证明利用 $\mathcal{I}_{\mathrm{bg}}$ 特征基在白化残差空间诱导的精确正交解耦，给出**零常数损失（系数恒为 1）**的紧致多维波形下界（数值实验表明本文线性极小极大收缩与该非线性通用下界之比达 $1.0003$！）。

---

### 定理 4（偏移正态透视风险全局凸性、仿射置信区间信息相变判据与无光滑性假设薄互层时变 $Q(t)$ 余项定理）

- **前提假设与定义**：
  设不确定正演算子族为 $\mathcal{Q}$，有界对称参数盒为 $\Theta_M = \{\theta \in \mathbb{R}^p : |\theta_j|\le M_j\}$，目标泛函为 $\ell = c^\top\theta$（不妨设 $c=e_1$，先验上界 $M_1 > 0$）。对任意线性估计器 $\hat{\ell}(u) = u^\top z$（$u\in\mathbb{R}^m$，**不施加标称点无偏约束**），其最坏偏差为 $b(u) = \sup_{Q\in\mathcal{Q}}\sum_{j=1}^p M_j |(X_Q^\top u - e_1)_j|$，噪声标准差为 $\sigma(u) = \|u\|_2$。对 $\alpha \in (0, 1/2)$，定义偏移正态分位函数 $\operatorname{cv}_{1-\alpha}(\kappa)$（$\kappa\ge 0$）为方程 $\Phi(\operatorname{cv}-\kappa) - \Phi(-\operatorname{cv}-\kappa) = 1-\alpha$ 的唯一正解。
- **定理陈述**：
  1. **严格凸性与透视联合凸性**：$\operatorname{cv}_{1-\alpha}(\kappa)$ 在 $[0,\infty)$ 上光滑且一、二阶导数具有精确闭式表达：
     $$\operatorname{cv}_{1-\alpha}'(\kappa) = \tanh\!\big(\kappa\,\operatorname{cv}_{1-\alpha}(\kappa)\big) \in [0,1),\qquad \operatorname{cv}_{1-\alpha}''(\kappa) = \operatorname{sech}^2\!\big(\kappa\,\operatorname{cv}_{1-\alpha}(\kappa)\big)\Big(\operatorname{cv}_{1-\alpha}(\kappa) + \kappa\,\operatorname{cv}_{1-\alpha}'(\kappa)\Big) > 0.$$
     其透视函数 $\Psi_{1-\alpha}(b,\sigma) = \sigma\,\operatorname{cv}_{1-\alpha}(b/\sigma)$（$\sigma>0$；$\Psi_{1-\alpha}(b,0)=b$）在 $(b,\sigma)\in\mathbb{R}_+^2$ 上**联合凸且关于两变元均严格递增**，并严格优于三角不等式界：对一切 $b>0,\sigma>0$，$\Psi_{1-\alpha}(b,\sigma) < b + z_{1-\alpha/2}\sigma$。
  2. **全局凸极小极大区间与精确信息相变充要判据**：精确 $(1-\alpha)$ 统一覆盖半宽 $\mathcal{R}_{1-\alpha}(u) = \Psi_{1-\alpha}(b(u), \|u\|_2)$ 是 $\mathbb{R}^m$ 上的全局凸函数，任何全局极小点 $u^* \in \arg\min_{u\in\mathbb{R}^m}\mathcal{R}_{1-\alpha}(u)$ 恒满足 $\mathcal{R}_{1-\alpha}(u^*) \le M_1$。进一步定义**算子稳健信噪增益比**：
     $$\Gamma^*(\mathcal{Q},M) := \sup_{\|w\|_2 = 1}\;\inf_{Q\in\mathcal{Q}} \left[M_1 (X_Q^\top w)_1 - \sum_{j=2}^p M_j |(X_Q^\top w)_j|\right].$$
     则**存在能够严格收窄先验区间 $[-M_1, M_1]$ 的 $(1-\alpha)$ 仿射置信区间（即 $\min_u \mathcal{R}_{1-\alpha}(u) < M_1$）的充分必要条件是**：
     $$\Gamma^*(\mathcal{Q},M) > z_{1-\alpha} = \Phi^{-1}(1-\alpha) \quad (\text{注意为单侧分位数，}95\%\text{ 下为 }1.64485\text{ 而非 }1.96\text{！}).$$
     当且仅当 $\Gamma^*(\mathcal{Q},M) \le z_{1-\alpha}$ 时，$u^* = 0$ 是全局最优仿射估计器。
  3. **无光滑性假设的任意薄互层时变 $Q(t)$ 路径等价与 Popoviciu 二阶频散界**：
     对观测窗起始时刻 $t_{\min}$ 以上的**任意可测不连续薄互层品质因子剖面** $Q(s) \in [Q_{\mathrm{lay},\min}, Q_{\mathrm{lay},\max}]$（令 $r(s)=1/Q(s) \in [r_{\mathrm{lay},-}, r_{\mathrm{lay},+}]$，无需任何连续或光滑假设），记其路径调和均值逆品质因子为 $\bar{r} = \frac{1}{t_{\min}}\int_0^{t_{\min}} r(s)\,ds \in [r_{\mathrm{eff},-}, r_{\mathrm{eff},+}]$。只要满足 $1 + p_{\min} r_{\mathrm{lay},+} > 0$，则覆盖层累积传播因子 $H_{\mathrm{over}}(\omega; r(\cdot)) = \exp\!\big(\int_0^{t_{\min}}\psi(r(s),\omega)ds\big)$ 与等效常品质因子传播因子 $H_{\mathrm{over}}(\omega; \bar{r}) = \exp\!\big(t_{\min}\psi(\bar{r},\omega)\big)$ 的一阶变分恒精确相消为零，其差仅由幂律频散二阶非线性项控制：
     $$\big|H_{\mathrm{over}}(\omega; r(\cdot)) - H_{\mathrm{over}}(\omega; \bar{r})\big| \le e^{-\frac{\omega t_{\min}}{2} r_{\mathrm{eff},-} e^{p r_{\mathrm{lay},+}}} \left[\exp\!\left(\frac{\omega t_{\min}}{2}|p|\sqrt{1+p^2}\,\frac{(r_{\mathrm{lay},+} - r_{\mathrm{lay},-})^2}{4}\right) - 1\right].$$
- **证明过程**：
  (1) 对隐函数方程 $\Phi(\operatorname{cv}-\kappa) - \Phi(-\operatorname{cv}-\kappa) = 1-\alpha$ 求导，利用 $\phi(\operatorname{cv}-\kappa)/\phi(\operatorname{cv}+\kappa) = e^{2\kappa\operatorname{cv}}$ 立得 $\operatorname{cv}'(\kappa) = \frac{e^{\kappa\operatorname{cv}}-e^{-\kappa\operatorname{cv}}}{e^{\kappa\operatorname{cv}}+e^{-\kappa\operatorname{cv}}} = \tanh(\kappa\operatorname{cv}) \in [0,1)$；再求导得 $\operatorname{cv}''(\kappa) = \operatorname{sech}^2(\kappa\operatorname{cv})(\operatorname{cv} + \kappa\operatorname{cv}') > 0$。由凸分析透视函数定理（Boyd & Vandenberghe, §3.2.6），严格凸函数 $\operatorname{cv}_{1-\alpha}$ 的透视 $\Psi_{1-\alpha}(b,\sigma)$ 在 $\mathbb{R}_+^2$ 联合凸。又 $\partial_b \Psi = \tanh(\kappa\operatorname{cv}) \ge 0$，且 $\partial_\sigma \Psi = \operatorname{cv}(\kappa) - \kappa\operatorname{cv}'(\kappa)$ 对 $\kappa$ 的导数为 $-\kappa\operatorname{cv}''(\kappa) < 0$，故 $\partial_\sigma \Psi$ 单调递减趋于其在 $\kappa\to\infty$ 的渐近下确界 $\lim_{\kappa\to\infty}[\operatorname{cv}(\kappa)-\kappa] = z_{1-\alpha} > 0$（因 $\alpha < 1/2$）。凸单调增函数与两个凸函数 $(b(u), \|u\|_2)$ 的复合 $\mathcal{R}_{1-\alpha}(u)$ 在 $\mathbb{R}^m$ 全局凸！
  (2) 取任意单位方向 $\|w\|_2 = 1$ 及小步长 $\epsilon > 0$，当 $\epsilon < 1/\sup_{Q\in\mathcal{Q}}|(X_Q^\top w)_1|$ 时，$1 - \epsilon(X_Q^\top w)_1 > 0$，故
  $$b(\epsilon w) = M_1 - \epsilon \inf_{Q\in\mathcal{Q}}\left[M_1(X_Q^\top w)_1 - \sum_{j=2}^p M_j|(X_Q^\top w)_j|\right].$$
  而当 $\epsilon \downarrow 0$ 时，$\kappa = b(\epsilon w)/\epsilon \to +\infty$，由 $\operatorname{cv}_{1-\alpha}(\kappa) = \kappa + z_{1-\alpha} + O(e^{-\kappa^2/2})$ 知 $\mathcal{R}_{1-\alpha}(\epsilon w) = b(\epsilon w) + \epsilon z_{1-\alpha} + o(\epsilon)$。故右方向导数 $\mathcal{R}_{1-\alpha}'(0; w) < 0$ 存在某方向 $w$ 成立当且仅当 $\Gamma^*(\mathcal{Q},M) > z_{1-\alpha}$；由 $\mathcal{R}_{1-\alpha}$ 的全局凸性，$u=0$ 不是全局极小点当且仅当存在下降方向，证得充要相变判据！
  (3) 对瞬时传播率 $\psi(r,\omega) = \omega[-\frac{1}{2}r e^{pr} + i(e^{pr}-1)]$ 在 $\bar{r}$ 处作带积分余项二阶 Taylor 展开：$\psi(r(s),\omega) = \psi(\bar{r},\omega) + \psi'(\bar{r},\omega)(r(s)-\bar{r}) + R_2(s)$。对 $s\in[0,t_{\min}]$ 积分，一阶项因 $\int_0^{t_{\min}}(r(s)-\bar{r})ds = 0$ 恒为零！又 $\psi''(\xi,\omega) = \omega p e^{p\xi}[-(1+p\xi/2) + ip]$，因 $p\le 0, \xi>0, 1+p\xi>0$，有 $e^{p\xi}\le 1$ 且 $|-(1+p\xi/2)+ip| \le \sqrt{1+p^2}$，故 $|\psi''(\xi,\omega)|\le \omega|p|\sqrt{1+p^2}$。由有界随机变量方差的 Popoviciu 不等式，$\frac{1}{t_{\min}}\int_0^{t_{\min}}(r(s)-\bar{r})^2 ds \le \frac{1}{4}(r_{\mathrm{lay},+} - r_{\mathrm{lay},-})^2$；结合 $|e^{z} - e^{z_0}| = |e^{z_0}|\cdot|e^{z-z_0}-1| \le |e^{z_0}|(e^{|z-z_0|}-1)$ 即得证！

---

### 定理 5（非凸算子扰动连续模量对任意非线性置信区间的通用下界定理）

- **前提假设与陈述**：
  设 $C(z) = [L(z), U(z)]$ 为**任意**（线性、非线性、检验反演或深度学习）在 $\mathcal{Q}\times\Theta_M$ 上具有统一 $(1-\alpha)$ 覆盖保证（$\inf_{(Q,\theta)\in\mathcal{Q}\times\Theta_M}\mathbb{P}_{Q,\theta}(c^\top\theta \in C(z)) \ge 1-\alpha$）的置信区间过程。定义非凸算子扰动连续模量：
  $$\omega_{\mathcal{Q},\Theta_M}(\delta) := \sup\Big\{|c^\top\theta^{(1)} - c^\top\theta^{(2)}| \;:\; (Q_1,\theta^{(1)}),(Q_2,\theta^{(2)})\in\mathcal{Q}\times\Theta_M,\; \|X_{Q_1}\theta^{(1)} - X_{Q_2}\theta^{(2)}\|_2 \le \delta\Big\}.$$
  则半宽函数 $\operatorname{hw}(z) = \frac{1}{2}(U(z)-L(z))$ 满足：
  $$\sup_{z\in\mathbb{R}^m}\operatorname{hw}(z) \ge \frac{1}{2}\lim_{\delta \uparrow 2 z_{1-\alpha}}\omega_{\mathcal{Q},\Theta_M}(\delta),\qquad \sup_{(Q,\theta)\in\mathcal{Q}\times\Theta_M}\mathbb{E}_{Q,\theta}[\operatorname{hw}(z)] \ge \sup_{0\le\delta < 2 z_{1-\alpha}} \omega_{\mathcal{Q},\Theta_M}(\delta)\big[\Phi(-\delta/2) - \alpha\big].$$
- **证明过程**：
  任取满足 $\delta = \|\mu_1 - \mu_2\|_2 < 2 z_{1-\alpha}$ 的可行对 $(\mu_i = X_{Q_i}\theta^{(i)}, a_i = c^\top\theta^{(i)})$，令 $E_i = \{z: a_i \in C(z)\}$。由覆盖保证 $\mathbb{P}_i(E_i) \ge 1-\alpha$ 及高斯分布总变差公式 $\operatorname{TV}(\mathcal{N}(\mu_1,I),\mathcal{N}(\mu_2,I)) = 1 - 2\Phi(-\delta/2)$，得 $\mathbb{P}_1(E_2) \ge \mathbb{P}_2(E_2) - \operatorname{TV} \ge 2\Phi(-\delta/2) - \alpha$，从而 $\mathbb{P}_1(E_1\cap E_2) \ge \mathbb{P}_1(E_1) + \mathbb{P}_1(E_2) - 1 \ge 2[\Phi(-\delta/2) - \alpha] > 0$（对偶地 $\mathbb{P}_2(E_1\cap E_2) \ge 2[\Phi(-\delta/2)-\alpha] > 0$）。在非空交集 $E_1\cap E_2$ 上 $C(z)$ 同时包含 $a_1, a_2$，故 $\operatorname{hw}(z) \ge \frac{1}{2}|a_1 - a_2|$ 恒成立！对 $\frac{1}{2}(\mathbb{P}_1 + \mathbb{P}_2)$ 积分即得期望半宽下界。证毕。

---

### 定理 6（算子不确定性子空间极小极大收缩算子与有界噪声放大定理）

- **前提假设与陈述**：
  设白化标称正演算子在正交奇异/子空间基下的第 $k$ 个模态观测满足 $z_k = s_k (1 + \Delta_{Q,k})\alpha_k + \varepsilon_k$，其中 $\mathbb{E}[\varepsilon_k^2]=1$，相对算子不确定性满足 $|\Delta_{Q,k}| \le \kappa_{Q,k}$，物理信号能量满足 $\mathbb{E}[\alpha_k^2] \le \tau_k^2$（记无偏有效信噪比 $\xi_k = \tau_k^2 s_k^2$）。在线性收缩估计器类 $\hat{\alpha}_k(w_k) = \frac{w_k}{s_k} z_k$ 中：
  1. 极小化最坏均方误差 $\sup_{\mathbb{E}\alpha_k^2\le\tau_k^2,\,|\Delta_{Q,k}|\le\kappa_{Q,k}} \mathbb{E}[(\hat{\alpha}_k(w_k) - \alpha_k)^2]$（在误差正交或最坏不相关二阶矩界 $(1-w_k)^2\tau_k^2 + w_k^2\kappa_{Q,k}^2\tau_k^2 + w_k^2/s_k^2$ 下）的唯一全局最优收缩权重为
     $$w_k^* = \frac{\xi_k}{\xi_k\big(1 + \kappa_{Q,k}^2\big) + 1} \in \left[0,\; \frac{1}{1+\kappa_{Q,k}^2}\right).$$
  2. **一致有界噪声放大界（消除逆 $Q$ 指数发散）**：对任意衰减奇异值 $s_k > 0$（即便 $s_k \to 0$），有效滤波增益满足
     $$g_{\mathrm{S3M}}(s_k) = \frac{w_k^*}{s_k} = \frac{\tau_k^2 s_k}{\tau_k^2 s_k^2(1+\kappa_{Q,k}^2) + 1} \le \frac{\tau_k}{2\sqrt{1+\kappa_{Q,k}^2}} < \infty,$$
     且当 $s_k \to 0$ 时 $g_{\mathrm{S3M}}(s_k) = O(\tau_k^2 s_k) \to 0$。
  3. **一致有界算子误差传播界**：即使算子相对误差 $\kappa_{Q,k} \to \infty$，算子失配诱导的误差放大比满足 $\frac{w_k^* \kappa_{Q,k}}{1} < \frac{\kappa_{Q,k}}{1+\kappa_{Q,k}^2} \le \frac{1}{2}$。
- **证明过程**：
  风险上界泛函 $J(w_k) = (1-w_k)^2\tau_k^2 + w_k^2(\kappa_{Q,k}^2\tau_k^2 + s_k^{-2})$ 对 $w_k$ 严格强凸，令一阶导数 $-2(1-w_k)\tau_k^2 + 2w_k(\kappa_{Q,k}^2\tau_k^2 + s_k^{-2}) = 0$，两边同乘 $s_k^2$ 解得 $w_k^* = \frac{\tau_k^2 s_k^2}{\tau_k^2 s_k^2(1+\kappa_{Q,k}^2)+1}$。对 $g_{\mathrm{S3M}}(s_k)$ 的分母应用算术—几何均值不等式 $\tau_k^2 s_k^2(1+\kappa_{Q,k}^2) + 1 \ge 2\tau_k s_k\sqrt{1+\kappa_{Q,k}^2}$ 立得噪声增益一致上界 $\frac{\tau_k}{2\sqrt{1+\kappa_{Q,k}^2}}$；同理对 $\frac{\kappa_{Q,k}}{1+\kappa_{Q,k}^2}$ 用 $1+\kappa_{Q,k}^2 \ge 2\kappa_{Q,k}$ 得算子误差上界 $1/2$。证毕。
