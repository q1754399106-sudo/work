# UQ-RTM P5 Gate-0 v2 预登记修正执行方案（冻结版 `PLAN_ZH.md`）

> **状态**：**运行前冻结版（FROZEN BEFORE v2 CONFIRMATION RUNS）**  
> **独立实验目录**：`uq_rtm_p5_land_multipath_v2_20261215/`（对 v1 目录 `uq_rtm_p5_land_multipath_20261214/` 及全部历史 `P0–P4.5` 目录保持 **100% 只读零改动**；零 Helmholtz LU 求解）  
> **修订动因**：针对 Gate-0 v1 暴露的 4 项具体缺陷（`P5_G0_3` 未过、VSP 低精度锚点绕过冲突检验、远偏移距面波切除重叠、渲染脚本键名错误）进行定向代码与方法修正，在**全新未使用确认种子**上重新预登记验证。

---

## 1. 相对 Gate-0 v1 的四项定向修复清单（不放宽任何安全门槛）

1. **加固外部锚点精度上限与零 AGC 联合准入门控（[`scripts/mp_core_v2.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_v2_20261215/scripts/mp_core_v2.py)）**：
   - 在 `lineage_policy_land_v2` 中新增硬性锚点不确定度上限 `anchor_max_sigma = 0.0040`（`4.0/1000`），拦截超宽 SE 弱锚点（如 v1 过度切分的 `SE = 37.4/1000` 与 `AREA_2/4 SE = 22–23/1000`）；新增零 AGC 振幅斜率联合准入门控（`surface_rms_slope_db_s ≤ -0.5 dB/s`），在进入 Q 融合前直接阻断 `FINALSTK.SGY (+2.54 dB/s)` 类 AGC 污染输入。
   - 在 `WP0-1 v2` 中新增对抗检验 **`weak_anchor_shared_pos`**（`SE_anchor ∈ [15, 35]/1000`），要求 v2 在 `zero` 与 `land_shared_bias` 上拒算率 `100%`（对比 v1 无上限策略的误开率）。
2. **42 步精确二分法地形停止面 + Snell 物理定标 `inc_max_deg = 60°`（[`scripts/build_dsa_bent_land_v2.m`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_v2_20261215/scripts/build_dsa_bent_land_v2.m)）**：
   - 以 42 步保证收敛二分法替代 v1 的 6 步牛顿迭代，彻底消除 `L302` 查表模式（`-82.5°:2.5°:82.5°`）在 `258.4 m` 陡坡上的 `0.330 m` 极掠射角停止残差（理论误差上界 `≤ 2^-42 · dx ≈ 1.8e-12 m`）；并缓存每测线唯一上行射线表以实现比特等价加速。
   - 针对 `L301` `3.4×` 强速度梯度下 Snell 折射角放大规律（与 v1 帕累托表 `50° → 0.804`, `55° → 0.834`），将陆地地下入射角主推上限由 `50°` 定标为 `60°`（`land_inc60`），同时全量导出 `[50°, 55°, 58°, 60°, 65°, 85°]` 帕累托前沿与 `L302` 左右地形翼部 `|w - w_sstr|` 诊断。
3. **`USGS DS-32 AREA_3` 机械监听道时窗质控与初至切除修复（[`scripts/wp03b_v2_usgs_ds32_real_land.py`](file:///c:/Users/qq175/Downloads/研究/uq_rtm_p5_land_multipath_v2_20261215/scripts/wp03b_v2_usgs_ds32_real_land.py)）**：
   - 在 `AREA_3` VSP 上实施机械 `ch3` 监听道峰时质控（`|tpk_ch3 - median| ≤ 0.04 s`），自动剔除底部 `6860–7200 ft` 异常监听记录（`tpk = 0.287 s` vs `0.107 s`），零省略汇报 `ch1/ch3`（`1260–6860 ft`）、`PROCESS.TXT 5400 ft` 二分段、原始 `ch1` 与 v1 `11` 段基线；地面资料改用清洁初至折射切除（`t < |h|/2100 + 0.08 s`），彻底消除远偏移距 `1150–1750 m` `W2` 空窗失误，并测试加固谱系六对照。
4. **剥离 `EBv2` 二阶空间收缩 & 修正渲染器嵌套键名解析**：按 v1 非阻断消融结论正式剥离 `EBv2` 空间收缩；修复 `wp02_usgs_ds32_audit.json` 嵌套 `areas` 读取与 NumPy `bool_` 序列化，保证冻结版 `render_and_audit_p5_v2.py` 零报错直出并达 `AUDIT_ERRORS = 0`。

---

## 2. 全新未使用随机种子（冻结前未触碰）

- 开发调试种子：`dev_seed = 202612160`（`N = 120`）
- 正式确认种子：`confirm_seed = 202612161`（`N = 1,000`），`stress_seed = 202612162`（`N = 240`）
- 浮点判定容差：`FLOAT_TOL = 1e-12`

---

## 3. Gate-0 v2 冻结硬性门控判据（`P5_G0_0` – `P5_G0_5`，运行后严禁修改）

| 门控 | v2 冻结硬性通过判据（与 `config.json` 机械绑定） |
|---|---|
| **`P5_G0_0`** | v2 `PRE_RUN_HASHES.txt` 100% 匹配；v1 `17/17` + 历史 `P0–P4.5` `77/77` 只读零改动；Python `8/8` + MATLAB `4/4` 单测全过（含 `L302` 67 角查表模式二分法停止误差 `≤ 1e-9 m`）；零 `NaN/Inf`；`AUDIT_ERRORS = 0`。 |
| **`P5_G0_1`** | 定理 5.1 解析边界 A/A'/B `≤ 1e-14`，Minimax `≥ 0.18766`，无锚与弱锚解析拒算均 `100%`；加噪蒙特卡洛：`land_prop_vel`、`land_unstruct_delay`、无锚 `land_shared_bias`、**弱锚 `zero` 与 `land_shared_bias`** 对 `R0` 95% CI 上界均 `≤ +0.005`，且无锚/弱锚拒算率均 `100%`。 |
| **`P5_G0_2`** | 与 v1 全部标准一致（全新种子 `202612161/202612162`）：`delay` & `delay_rand_path` 对 P4.5 上界 `< -0.005`；`wide/alias/H1–H4` 非劣且尾部不恶化；`zero` 误开主表 `≤ 0.5%`、共享正偏+锚 `≤ 2%`；全部陆地与 `14–34 Hz` 窄带安全且 `land_statics/land_offset_nmo` 严格优于 `R0`。 |
| **`P5_G0_3`** | `land_inc60` 在 `L301` 满足 `ovb_clip ≤ 1e-4`、`res_clip == 0`、`|tanc - sstr| ≤ 0.30 ms`、`n_eff / n_eff(sc18) ≥ 0.85`、盖层 `>60°` 权重降幅 `≥ 80%`；在 `L302` 满足 `res_clip == 0` 且 67 角查表地形停止误差 `≤ 1e-9 m`。 |
| **`P5_G0_4`** | **事后修复核验**：`L302` 无截断门控 `|G_HF - 1.0| ≤ 1e-12`；`L301` 非穿井回退 `1.000000×` 并记录机会损失。 |
| **`P5_G0_5`** | `USGS DS-32` SHA-256 核验、零 AGC `RMS ≤ -0.5 dB/s`、穿井 `≤ 250 m`、重叠 `≥ 15 Hz`、监控道质控后 `ch1/ch3` VSP `SE ≤ 4.0/1000`、远偏移距 `W2 fc_hi ≥ 15 Hz`、弱锚 VSP 拒算、`FINALSTK` AGC 拦截与远距井拒算全通过。 |
