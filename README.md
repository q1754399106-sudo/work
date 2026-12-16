# 研究工作归档

本仓库主要记录地震衰减（Q）补偿研究，涵盖叠后道集恢复、Q 值估计、叠前 AVO 保幅和逆时偏移成像。目前的研究重点是 Q 估计有误时，如何恢复深部反射的有效频带并控制过补偿。

## 研究进展（截至 2026-12-16）

当前主线是 Q 估计不确定时的叠前 Q 补偿逆时偏移（UQ-RTM）。下表按时间倒序列出最近的预登记实验，先写未通过项；完整数字、反例和失误见各报告第 0 节。各阶段的目录、标签和一句话效果见[研究目录总览](地震衰减补偿研究/README.md)，全部报告见[报告索引](reports/README.md)。

| 日期 | 实验 | 预登记裁决与主要不利结果 | 报告 |
|---|---|---|---|
| 12-16 | ID-Rule v1.0 误判率推导 | V1–V4 全部通过。规则对共同颜色偏差没有保护：Δβ_c = −0.15、低噪时误开率 0.73–0.75；块间相关 ρ = 0.2 时误开 5.6%–10.3%；η₈₀ 代码失误已事后修补（非预登记确认）；Viking W4 颜色校正后 1/Q 为负，原因当前尚未查明 | [结果](地震衰减补偿研究/id_rule_error_rates_20261216/RESULTS_ZH.md) |
| 12-15 | P5 陆地多路径 Gate-0 v3 | 5/6，P5_G0_2 的 `wide` 子项未过（95% 区间上界超门槛 0.00004–0.00052，区间都包含零），Stage 1 仍锁定；实验目录尚未上传，只有报告 | [结果](reports/P5_GATE0_V3_RESULTS_20261215_ZH.md) |
| 12-15 | P5 Gate-0 v2 | 4/6，P5_G0_2（门槛设计失误）与 P5_G0_5（VSP 锚点标准误超上限）未过 | [结果](reports/P5_GATE0_V2_RESULTS_20261215_ZH.md) |
| 12-15 | P5 Gate-0 v1 | 5/6，P5_G0_3 未过；陆地数据准入 6 个候选中只有 USGS DS-32 通过 | [结果](reports/P5_GATE0_RESULTS_20261215_ZH.md) |
| 12-12 | P4.5 相位检查与校准来源 | 13 项冻结判据通过；delay 收益仍低于 P4.4 新检查，坏锚点或来源误标时会触发有害补偿 | [结果](reports/UQ_RTM_P4_5_PHASE_CALIBRATION_20261212_ZH.md) |
| 12-12 | P4.4 共同幅相偏差与可辨识性 | C2 未过；共污染可以穿过一致性检查 | [结果](reports/UQ_RTM_P4_4_IDENTIFIABILITY_20261212_ZH.md) |
| 12-09 | P4 陆地二维实测（Utah FORGE） | 3/7 | [结果](reports/UQ_RTM_P4_LAND_EVIDENCE_20261209_ZH.md) |
| 12-09 | P3 多工区实测与审稿修订 | 原 P3 6/8（G3、G6 未过，保留）；修订的 3 项前瞻检查通过 | [结果](reports/UQ_RTM_P3_FIELD_EVIDENCE_20261209_ZH.md) · [修订](reports/UQ_RTM_P3_REV_RESPONSE_REPORT_20261209_ZH.md) |
| 12-08 | RNPE / BayesQ v3 估 Q 前端 | 1/8，只有完整性与单元测试 G0 通过；一维盲 Volve 测试中经典 Student-t 贝叶斯前端（平均绝对误差 4.22）反超神经前端 RNPE v3（7.01）；单参数模型 4–25 Hz 模拟虚警率 14.0% / 13.0%，超过 ≤5% 门槛 | [结果](reports/RNPE_BAYESQ_V3_CLOSURE_20261208_ZH.md) |
| 12-07 | P2 主刊验证 | 7/9，G2、G7 未过 | [结果](reports/UQ_RTM_P2_GEOPHYSICS_20261207_ZH.md) |
| 12-02 | P0 整改 / P1 主刊验证 | P0 4/7；P1 4/7 | [P0](reports/UQ_RTM_P0_REMEDIATION_20261202_ZH.md) · [P1](reports/UQ_RTM_P1_GEOPHYSICS_20261202_ZH.md) |

### 方法与源码入口

- **UQ‑RTM 成像**：[P2 实验目录](地震衰减补偿研究/uq_rtm_p2_geophysics_20261207/) · [P1 实验目录](地震衰减补偿研究/uq_rtm_p1_geophysics_20261202/) · [P1 独立评审](reports/PEER_REVIEW_UQ_RTM_P1_20261207_ZH.md) · [方法修订与验证方案（草案）](地震衰减补偿研究/UQ_RTM_METHOD_REVISION_PLAN_20261207_ZH.md)
- **陆地实测与机制研究**：[P4 陆地](地震衰减补偿研究/uq_rtm_p4_land_20261209/) · [P4.4](地震衰减补偿研究/uq_rtm_p4_4_identifiability_20261212/) · [P4.5](地震衰减补偿研究/uq_rtm_p4_5_phase_calibration_20261212/) · [P5 v1](地震衰减补偿研究/uq_rtm_p5_land_multipath_20261214/) · [P5 v2](地震衰减补偿研究/uq_rtm_p5_land_multipath_v2_20261215/) · [ID-Rule 误判率](地震衰减补偿研究/id_rule_error_rates_20261216/)
- **估 Q 与成像耦合**：[RNPE Gate 0](地震衰减补偿研究/rnpe_qest_gate0_20261207/) · [BayesQ–RTM 耦合](地震衰减补偿研究/bayes_q_rtm_coupling_20261207/) · [RNPE / BayesQ v3](地震衰减补偿研究/rnpe_bayesq_v3_closure_20261208/)

已止损或暂缓的支线：FK 差分估 Q 0/6；RNPE Gate 0 0/6；BayesQ–RTM 耦合 2/7；叠前 AVO 重设计 v1 与 Rev 2 均 0/8。叠后道集补偿线已于 2026-11-19 至 11-20 封盘，结论见[阶段总结](地震衰减补偿研究/final_report_20261025/REPORT_ZH.md)；截至 12-14 的阶段总账见[总账与审计索引](reports/RESEARCH_STAGE_SUMMARY_AND_AUDIT_INDEX_20261214_ZH.md)。

## 仓库目录

| 文件夹 / 文件 | 内容 |
|---|---|
| [地震衰减补偿研究/](地震衰减补偿研究/README.md) | 自 2026-10-19 起的 162 个实验目录，按二十个阶段列出中文名、标签、效果和优点（数据源为 `目录标签.csv`）；早期交付压缩包在其中的 `交付压缩包/` |
| [reports/](reports/README.md) | 研究报告、预登记方案、独立评审与勘误，[按研究线编排的索引](reports/README.md) |
| [数值分析/](数值分析/README.md) | 课程索引、逐讲笔记、复习试题全解及审校记录 |
| [DeepTutor/](DeepTutor/README.md) | DeepTutor 本地安装与启动脚本 |
| [c_drive_cleanup_20261024/](c_drive_cleanup_20261024/README.md) | C 盘自动维护脚本 |
| `研习-*.zip` | 「研习」项目压缩包（完整项目、静态网站、Vercel 上线包），按原样保留 |

### 早期叠后补偿研究

- [研究目录总览（中文名与标签）](地震衰减补偿研究/README.md)
- [2026-10-25 阶段总结](地震衰减补偿研究/final_report_20261025/REPORT_ZH.md)
- [怎么选方法](地震衰减补偿研究/README.md#怎么选方法叠后阶段摘自-2026-10-25-最终报告)：Q 可信时用文献方法 SC，Q 可能有误时用 QScan＋SC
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
