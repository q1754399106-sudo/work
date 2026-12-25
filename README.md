# 研究工作归档

本仓库主要记录地震衰减（Q）补偿研究，涵盖叠后道集恢复、Q 值估计、叠前 AVO 保幅和逆时偏移成像。目前的研究重点是 Q 估计有误时，如何恢复深部反射的有效频带并控制过补偿。

## 最新研究进展 · 2026-12-16

截至 2026-12-16，研究主线已收敛为 **“衰减可辨识性条件 + 门控开关规则 + 跨海陆适用边界”**。下表汇总 2026-12-08 以来的预登记核验结果（**含未通过项与限制条件，不省略失败结论**）；完整阶段总账见 [阶段性成果总账与审计索引（2026-12-14）](reports/RESEARCH_STAGE_SUMMARY_AND_AUDIT_INDEX_20261214_ZH.md)。

| 阶段 / 实验 | 预登记裁决 | 已确认进展与主要失败 / 边界项 | 报告与源码 |
|---|---|---|---|
| **门控—RTM 算子桥接**（`2026-12-16`） | **6/7 PASS**（`J1 FAIL`） | 验证门控判定进入 RTM 图像的传递与损益平衡点（`J2–J7` 过）；但 `J1 FAIL`（`η=0` 算子图像谱倾斜系统偏低于 `K·η̂`，最不利比值 `0.800` vs `[0.85, 1.15]`），`J6 PASS` 证实生产逐频读法 `mono` 存在响应压缩（`0.481–0.707`）；未独立约束反射率颜色差 `Δβ_c` 时门控不能保证补偿有益；同核同速验证（非实测效果） | [结果报告](地震衰减补偿研究/eta_to_rtm_bridge_20261216/RESULTS_ZH.md) |
| **ID-Rule v1.0 误判率推导**（`2026-12-16`） | **4/4 PASS**（含事后补丁） | 证明 `ID-Rule v1.0` 在白反射率、块间独立下虚警 ≤2.5%，但**对深浅层颜色差 `Δβ_c` 无统计保护**（数据越干净越易将颜色差判为衰减）；初版 `mde` 代码存在二分上界失误，`η₈₀`/`Q₈₀` 为事后补丁补充；Viking W4 井颜色校正矛盾尚未查明 | [结果报告](地震衰减补偿研究/id_rule_error_rates_20261216/RESULTS_ZH.md) |
| **P5 陆地多路径解耦 Gate-0 v1→v4**（`2026-12-14–16`） | **v4 6/6 PASS**（v1 5/6、v2 4/6、v3 5/6） | `N=4,000` 大样本功效确认全项通过并解锁 Stage 1（`AUDIT_ERRORS=0`）；残余限制：`delay` 存在有限样本最差 10% 过补尾部代价，`USGS DS-32 AREA_3` VSP 因 `SE = 4.071 > 4.000` 保守关停，`L302` 成像域净效应（`P4_G6`）待 Stage 1 全深度 RTM 实证，`P5_G0_4` 为事后修复核验 | [v4 方案](reports/P5_GATE0_V4_PLAN_20261216_ZH.md) · [v4 完整结果](reports/P5_GATE0_V4_RESULTS_20261216_ZH.md) · [v1](地震衰减补偿研究/uq_rtm_p5_land_multipath_20261214/) / [v2 源码](地震衰减补偿研究/uq_rtm_p5_land_multipath_v2_20261215/) |
| **P4 陆地 2D 与 P4.4/P4.5 机制**（`2026-12-12–14`） | P4 **3/7**、P4.4 **8/9**、P4.5 **12/12 PASS** | Utah FORGE `L301` 呈正向泛化，`L302` 划定缺静校正陡地形失效边界（`G2/G4/G5/G6 FAIL`）；P4.4 构造共同幅相不可辨识下界（`C2_wide FAIL`）；P4.5 停留在 49 频点零维合成模型且依赖强外证精度假设 | [P4 报告](reports/UQ_RTM_P4_LAND_EVIDENCE_20261209_ZH.md) · [P4](地震衰减补偿研究/uq_rtm_p4_land_20261209/) · [P4.4](地震衰减补偿研究/uq_rtm_p4_4_identifiability_20261212/) · [P4.5](地震衰减补偿研究/uq_rtm_p4_5_phase_calibration_20261212/) |
| **P2 公平消融 & P3 北海多盆地实测**（`2026-12-08–10`） | P2 **7/9**、P3 **6/8 PASS** | 合成 4-SLS 中 `20 dB` 软帽贡献 `71.0%–99.2%` 过补偿保护；P3 大修提出 `ID-Rule v1.0`（前瞻 `viking_wc` 启用通过，尚缺关闭分支前瞻实测），同时明确固定配准井震标定未高于未补偿基线 `R0_Eq`、局部估计 `σ̂_Q` 为负面结果 | [P2 报告](reports/UQ_RTM_P2_GEOPHYSICS_20261207_ZH.md) · [P2](地震衰减补偿研究/uq_rtm_p2_geophysics_20261207/) · [P3](地震衰减补偿研究/uq_rtm_p3_field_20261209/) · [P3 大修与回复](reports/UQ_RTM_P3_REV_REBUTTAL_20261209_ZH.md) |

### 核心导航与已止损支线

- **UQ‑RTM 主线（P1–P5）** · [P1](地震衰减补偿研究/uq_rtm_p1_geophysics_20261202/) · [P2](地震衰减补偿研究/uq_rtm_p2_geophysics_20261207/) · [P3 实测](地震衰减补偿研究/uq_rtm_p3_field_20261209/) · [P3 大修](地震衰减补偿研究/uq_rtm_p3_rev_20261209/) · [P4 陆地](地震衰减补偿研究/uq_rtm_p4_land_20261209/) · [阶段总账与审计索引](reports/RESEARCH_STAGE_SUMMARY_AND_AUDIT_INDEX_20261214_ZH.md)
- **可辨识性与理论核验** · [P4.4 幅相不可辨识](地震衰减补偿研究/uq_rtm_p4_4_identifiability_20261212/) · [P4.5 相位校准](地震衰减补偿研究/uq_rtm_p4_5_phase_calibration_20261212/) · [ID-Rule 误判率](地震衰减补偿研究/id_rule_error_rates_20261216/RESULTS_ZH.md) · [门控—RTM 桥接](地震衰减补偿研究/eta_to_rtm_bridge_20261216/RESULTS_ZH.md)
- **已止损 / 暂缓支线（负面结果留档）** · [RNPE／BayesQ v3（1/8 PASS，经典 Student-t 4.22 优于神经 7.01）](reports/RNPE_BAYESQ_V3_CLOSURE_20261208_ZH.md) · [扩散先验 + SMC（0/6 PASS）](reports/FK_DIFF_QCOMP_GATE0_20261202_ZH.md) · [Volve AVO 闭环（0/8 PASS）](reports/VOLVE_AVO_P0_REDESIGN_20261202_ZH.md)

## 仓库目录

| 文件夹 / 文件 | 内容 |
|---|---|
| [PCDL_AC_物理约束深度学习衰减补偿研究/](PCDL_AC_物理约束深度学习衰减补偿研究/README.md) | **专题整理**：Gao (2025) 物理约束深度学习衰减补偿 4 轮完整源码、交互架构图、15 格相图、Volve 10 井实测与红队审计 |
| [地震衰减补偿研究/](地震衰减补偿研究/README.md) | 自 2026-10-19 起的研究目录，按实验列出方法、效果、适用条件和状态 |
| [reports/](reports/) | 研究报告、预登记方案、独立评审与勘误 |
| [数值分析/](数值分析/README.md) | 课程索引、逐讲笔记、复习试题全解及审校记录 |
| [DeepTutor/](DeepTutor/README.md) | DeepTutor 本地安装与启动脚本 |
| [c_drive_cleanup_20261024/](c_drive_cleanup_20261024/README.md) | C 盘自动维护脚本 |
| `研习-*.zip` | 「研习」项目压缩包（完整项目、静态网站、Vercel 上线包），按原样保留 |

### 早期叠后补偿研究

- [研究目录总览（中文名与标签）](地震衰减补偿研究/README.md)
- [2026-10-25 阶段总结](地震衰减补偿研究/final_report_20261025/REPORT_ZH.md)
- [怎么选方法](地震衰减补偿研究/README.md#怎么选方法摘自最终报告)：Q 可信时用文献方法 SC，Q 可能有误时用 QScan＋SC
- [本研究方法的统一入口](地震衰减补偿研究/compensation_package_20261024/README_ZH.md)（不含 SC）

2026-10-26 起，研究目录从仓库根目录整体移入 `地震衰减补偿研究/`。实验目录保留原英文名，彼此的相对位置不变，脚本里按 `fileparts(root)` / `Path(__file__).parents[1]` 找同级目录的写法照常可用。旧文档里写的 `xxx_2026xxxx/` 路径都指这个文件夹下的同名目录。

## 获取完整资料

较大的文件和交付压缩包使用 Git LFS 保存。完整下载请安装 Git LFS 后执行：

```bash
git lfs install
git clone https://github.com/q1754399106-sudo/work.git
cd work
git lfs pull
```

GitHub 的网页源码压缩包可能只包含 LFS 指针；需要实际数据时使用上面的命令。

## 归档范围

保存研究文件、结果和已有压缩包；排除可重建的 Python 虚拟环境、已安装的第三方依赖、字节码缓存、实验缓存（`cache/`）、系统临时文件和本地凭证。排除规则见 [.gitignore](.gitignore)。原有压缩包按原样保存，没有重新打包。运行失败与未通过门槛的实验同样保留，上传归档不代表研究结果已获验收。

这是文件快照，不包含聊天记录。运行脚本可能仍需配置 MATLAB、本地路径及各阶段依赖；请先阅读对应目录说明。
