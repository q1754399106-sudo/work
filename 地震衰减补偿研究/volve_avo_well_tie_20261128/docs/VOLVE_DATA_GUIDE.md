# Equinor Volve 公开数据集：选井、叠前道集清单与获取指南

> 本文档面向 **Volve 实测道集自校准 Q 补偿 → AVO 井震定量对比闭环**，梳理已核实的 Equinor Volve 公开数据文件清单、具备偶极横波（`DTS`）与 VSP 的优选井梯队、高效下载步骤及关键避坑说明。

---

## 一、优先获取的核心地震文件清单

Equinor Volve 公开地震数据核心包含两期 3D 4C OBC 采集：**ST0202**（2002 年投产前基线）与 **ST10010**（2010 年生产期监测）。两期地震网格满足精确几何映射关系：

$$\text{XL}(\text{ST10010}) = \text{XL}(\text{ST0202}), \qquad \text{IL}(\text{ST10010}) = 2 \times \text{IL}(\text{ST0202}) - 1$$

### 1. 必下核心文件（完整叠前道集 + 速度体）

| 优先级 | 文件名 / 目录线索 | 大小参考 | 数据说明与用途 |
| :---: | :--- | :---: | :--- |
| **P0（主实验必选）** | `ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy` | ~18.9 GiB（20.3 GB） | **ST0202 2008 重处理 PZ 双检合并 TTI Kirchhoff 叠前深度偏移（PrSDM）CIP 叠前道集（转回 PP 时间域）**。最关键优势：① 完整叠前道集，无角栈间标定污染；② 2002 年投产前基线采集，天然避开 2008 年后生产注水引起的 4D 流体替换干扰。 |
| **P0（速度映射）** | `ST10010ZC11-MIG-VEL.MIG_VEL.VELOCITY.3D.JS-017527.segy`（及同目录 `ST0202R08` 速度体） | ~数百 MB | 3D TTI 偏移速度体，用于结合井控 VSP 时深关系做精确偏移距→入射角 $\theta(t_0, x)$ 与倾斜射线路径 $t^*(t_0, \theta)$ 映射。 |
| **P1（辅助/对照）** | `ST0202R08_PS_PSDM_RAW_PP_TIME.MIG_RAW.POST_Stack.3D.JS-017534.segy`、`ST10010ZC11_PZ_PSDM_KIRCH_FULL_D.MIG_FIN.POST_STACK.3D.JS-017536.segy` | 数百 MB–1 GB | 叠后全叠加参照体，用于快速核查井旁构造倾角与层位标定。 |
| **P2（降级备选）** | `ST10010ZDC12-PZ-PSDM-KIRCH-NEAR-MID-T.MIG_FIN.POST_STACK.3D.JS-017534.segy`（同系列 NEAR / MID / FAR 部分角叠加） | 各数百 MB | 仅当 CIP 叠前道集受限时作为部分角栈辅助对照（注意：2010 年采集可能叠加 4D 流体变化，且需核查各角栈间独立增益）。 |

---

## 二、选井优先级与目录定位（偶极横波 `DTS` + VSP 交集）

Volve 官方测井与井中地震目录采用双归档结构：
- **按学科目录**：`08. Well_logs/`（含 `08.VSP_VELOCITY/`、岩石物理 LAS/DLIS 与 `Volve Inventory.xlsx/.csv` 清单）与 `Seismic/VSP/`（或 `Seismic VSP/`）；
- **按井眼目录**：`09. Well_logs_pr_WELL/<WELL_NAME>/`（单井聚合 LAS、DLIS、井斜轨迹 survey 与该井专属 VSP/checkshot）。

### 推荐选井梯队

| 梯队 | 候选井眼 | 偶极横波（`DTS`）现状 | VSP / Checkshot 现状 | 选井要点与注意事项 |
| :---: | :--- | :--- | :--- | :--- |
| **第一梯队（首选核查）** | `15/9-F-1 A`、`15/9-F-1 B` | 文献公认具备完整高质量 `DT` + 偶极 `DTS` + `RHOB` | `15/9-F-1` 系列含 VSP / checkshot 资料 | **避开 `15/9-F-1 C`**（缺声波曲线）；F 系列为斜井，必须按井斜轨迹投影到 3D 地震 `(IL, XL)` 提道集。 |
| **第一梯队（首选核查）** | `15/9-F-11 A`、`15/9-F-11 T2` | `15/9-F-11 A` / `T2` 具备实测 `DTS` | 公开包中明确包含 `15/9-F-11 T2` 的 Walkaway VSP 数据包 | **避开 `15/9-F-11 B`**（缺声波）；`F-11` 井斜较大，需检查井眼穿层段在 Hugin 顶底的横向位移与地层倾角。 |
| **第二梯队（直井基准）** | `15/9-19 SR`、`15/9-19 A`、`15/9-19 BT2` | 勘探/评价井，具备经典 `DT`/`RHOB`/岩心，但不同井眼 `DTS` 覆盖完整度有差异 | 含早期标准零偏移距 VSP / checkshot，井震标定最干净 | 若你们前期“CW-BOSR 估 Q 命中 VSP”用的正是 `15/9-19` 系列，下载后务必先用 `scripts/audit_volve_inventory.py` 核实目的层段是否有连续实测 `DTS`/`DT4S`；若局部缺失，则改以 `15/9-F-1 A/B` 或 `F-11 A/T2` 作 AVO 井震主验证井。 |
| **备选补充** | `15/9-F-15 A`、`15/9-F-15 D` | 需以实际 LAS 头道实测核查为准 | 公开包中含 `15/9-F-15 A` Walkaway VSP 数据包 | 可作跨井盲验候选。 |

### LAS 曲线助记符与单位防坑清单
- **P 波时差**：常见列名 `DT`、`DTC`、`DT4P`、`AC`
- **S 波时差（偶极横波）**：常见列名 `DTS`、`DT4S`、`DTSM`（注意区分实测曲线与岩石物理预测曲线）
- **体密度**：常见列名 `RHOB`、`DEN`、`ZDEN`（单位通常 `g/cm3` 或 `kg/m3`）
- **单位自动换算**：
  - `us/ft` → $V = 304800 / \text{DT}$ (m/s)
  - `us/m` → $V = 10^6 / \text{DT}$ (m/s)

---

## 三、高效获取步骤（避免盲下 5 TB 整库）

Equinor Volve 全库约 5 TB（40,000+ 文件），**切忌浏览器整包下载**。推荐采用“OSDU 匿名直下核心叠前道集 + Equinor 官方按目录挑下载测井/VSP”的组合方式：

### 步骤 1：零注册快速获取核心叠前 CIP 道集（推荐先下）
OSDU 社区在 AWS S3 维护了公开免鉴权的 Volve 地震测试桶，直接包含 `ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy`：

```bash
# 1. 安装 AWS CLI 后，先列出桶内 Volve 地震目录（免账号，--no-sign-request）
aws s3 ls s3://osdu-seismic-test-data/volve/ --recursive --no-sign-request

# 2. 直接下载 ST0202R08 叠前 CIP 道集（约 18.9 GiB）到本地 data/raw/seismic/
aws s3 cp \
  s3://osdu-seismic-test-data/volve/seismic/st0202/prestacks/ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy \
  ./data/raw/seismic/ \
  --no-sign-request
```

### 步骤 2：从 Equinor 官方门户按需下载测井、VSP 与速度体
1. 访问 Equinor 开放数据门户 [data.equinor.com](https://data.equinor.com)（或 Databricks Marketplace 中的 *Volve Data Village*），注册/登录并同意 Equinor Open Data Licence，获取 **Azure Blob SAS URL**。
2. 安装 **Microsoft Azure Storage Explorer**（图形化按需挑下载）或 **AzCopy**（命令行断点续传）：
   - **仅挑选下载以下 4 个子目录**（总计仅数 GB，而非 5 TB）：
     1. `08. Well_logs/08.VSP_VELOCITY/`（及 `Seismic/VSP/`）
     2. `09. Well_logs_pr_WELL/` 下的候选井文件夹（`15_9_19*`、`15_9_F_1*`、`15_9_F_11*`、`15_9_F_15*`）
     3. `08. Well_logs/Volve Inventory.*`（全局清单）
     4. `Seismic/` 下的 `ST10010ZC11-MIG-VEL*.segy` 及 `ST0202R08` 处理报告 PDF（核查 Gate 0 处理流程！）
   - 使用 `azcopy` 断点续传单目录示例：
     ```bash
     azcopy copy "<YOUR_SUBFOLDER_SAS_URL>" "./data/raw/well_logs/" --recursive=true
     ```

### 步骤 3：本地目录约定与一键资产体检
将数据按以下目录放入工程后，运行内置清单审计脚本即可自动筛出“同时满足实测 `DTS` + 完整 `DT/RHOB` + 有效深度段”的最佳验证井：

```text
data/raw/
├── seismic/
│   ├── ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy
│   └── ST10010ZC11-MIG-VEL.MIG_VEL.VELOCITY.3D.JS-017527.segy
├── wells/
│   ├── 15_9_F_1A/   (*.las, survey.csv)
│   ├── 15_9_F_11A/  (*.las, survey.csv)
│   └── 15_9_19_SR/  (*.las, survey.csv)
└── vsp/
    ├── well_td.csv   # 两列: tvdss_m, twt_s
    └── vsp_q.csv     # 两列: twt_s, q_vsp (或 z_m, q_vsp)
```

执行资产自动体检：
```bash
python scripts/audit_volve_inventory.py --wells-dir data/raw/wells --seismic-dir data/raw/seismic
```
