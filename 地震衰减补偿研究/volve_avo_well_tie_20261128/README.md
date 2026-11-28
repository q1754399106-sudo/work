# Volve 实测道集自校准 Q 补偿与 AVO 井震定量对比实验框架

本工程严格按照锁定的实测闭环规格构建，将合成端三关（`A1b → A2-EB → A3`）无缝映射到 **Equinor Volve 公开叠前道集 + 偶极声波测井 + VSP** 实测端，同时内置零数据依赖的 Volve 风格薄层高频调谐粘弹性合成测试集，确保在下载实测数据之前即可完成全链路代码验证。

## 核心能力一览
- **Volve 数据指南与资产体检**：[docs/VOLVE_DATA_GUIDE.md](docs/VOLVE_DATA_GUIDE.md) 与 `scripts/audit_volve_inventory.py`，一键核查下载井眼的 `DT`/`DTS`/`RHOB` 实测覆盖率、单位与 SEG-Y 道头。
- **Gate 0 真振幅与预处理体检**：核查增益异常、远近道谱斜率与 VSP Q 物理符号一致性及原始近道井震标定基线。
- **非 Q 干扰隔离前处理**：井旁倾角对齐超级道集（3×3 / 5×5）、仅低阶光滑抛物线 RMO（严禁逐道 trim statics）、精确射线追踪斜路径 $t^*(t_0, \theta)$ 与 5°–32° 线性角窗截断。
- **可插拔算法接口**：通过配置或 Python 插件直接挂载你的 `CW-BOSR` 估 Q 模块与 `A2-EB` 自校准算子，内置 5 组消融基线（`M0 Raw`、`M1 SpecBal/0-offset`、`M2 Conv-InvQ`、`M3 Proposed`、`M4 VSP-Q Oracle`）。
- **高频调谐双口径正演基准**：Backus 等效介质平均（同步输出 Thomsen $\varepsilon, \delta, \eta$ 供 Gate 1 诊断）+ 多层精确 Zoeppritz 一次波褶积 + 1D 弹性全波 Kennett 反射率法核查；同时运行 **Protocol A（状态独立匹配子波，含高频调谐）** 与 **Protocol B（统一 Common-Bandpass，剥离拓频混淆）**。
- **无泄漏标定与过关判据**：稳健 Huber Shuey 两项提取、仅基于上覆参考窗 $\Omega_{\mathrm{ref}}$ 的单共享标定因子 $\alpha$ 外推、标定无关极化角 $\theta_{\mathrm{AVO}}$ 与预注册 **C1–C5 过关红线** + **Gate 0/1/2 三层诊断闸门**。
- **论文级成图与总表**：自动产出 `Fig1_gathers_spectra.png`、`Fig2_dual_protocol_avo.png`、`Fig3_pg_crossplot_sensitivity.png` 及 `Table1_metrics.md/.csv`。

## 快速上手

### 1. 创建 Python 环境（Python ≥ 3.10）
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# 安装核心依赖（读取真实 Volve SEG-Y / LAS 请附加 [volve-io]）
pip install -e ".[volve-io,dev]"
```

### 2. 零数据运行内置 Volve 风格薄层高频调谐闭环验证
```bash
python scripts/run_synthetic_smoke.py --output-dir outputs/smoke_run
pytest -v
```

### 3. 克隆仓库后一键拉取实测 Volve 数据并复现闭环
为保持 Git 仓库轻量且符合 Equinor 开放数据协议，仓库不直接提交大体积原始 `.segy/.las/.pdf` 二进制，而是提供**一键数据回填脚本**（自动从 OSDU 公开 Volve S3 桶拉取 `15/9-F-11 A` / `15/9-F-1 A` 测井、VSP 时深，并用 HTTP Range 精准截取 11.86 MB 的 `ST0202R08` 5×5 叠前 CIP 超级道集，无需下载 20.3 GB 整库）：

```bash
# 第一步：一键拉取 Volve 实测数据（约 43 MB 总流量）
python scripts/hydrate_volve_data.py

# 第二步：运行内置参考算子复现真实 Volve 15/9-F-11 A 实测闭环（outputs/volve_real_f11a/）
python scripts/run_volve_experiment.py \
  --config configs/volve_f11a_real.yaml --inline 10203 --xline 2270

# 第三步：挂载你自己的生产版 CW-BOSR 估 Q 与 A2-EB 自校准模块：
python scripts/run_volve_experiment.py \
  --config configs/volve_f11a_real.yaml --inline 10203 --xline 2270 \
  --q-estimator-hook my_pkg.cw_bosr:estimate_q \
  --compensator-hook my_pkg.a2_eb:self_calibrated_compensate
```

> 完整实验规格书见 [docs/EXPERIMENT_SPEC.md](docs/EXPERIMENT_SPEC.md)，实测数据选井与下载说明见 [docs/VOLVE_DATA_GUIDE.md](docs/VOLVE_DATA_GUIDE.md)，已复现的实测总表与成品图已归档在 `outputs/volve_real_f11a/`。

## 挂载自定义 `CW-BOSR` 与 `A2-EB` 接口规范
在你的模块中暴露如下签名的两个函数即可零修改接入整套消融与评估体系：
```python
def estimate_q(gather: np.ndarray, t: np.ndarray, angles_deg: np.ndarray, ctx: dict) -> np.ndarray:
    """
    参数:
        gather: shape (n_time, n_angles), 规范化后的井旁角度道集
        t: shape (n_time,), 双程走时 (s)
        angles_deg: shape (n_angles,), 入射角 (deg)
        ctx: 运行上下文（含参考频率 f_ref_hz、时窗边界、采样率等）
    返回:
        q_profile: shape (n_time,), 沿双程走时 t 的有效/层状 Q(t) 估计
    """

def self_calibrated_compensate(
    gather: np.ndarray,
    t: np.ndarray,
    angles_deg: np.ndarray,
    q_profile: np.ndarray,
    t_star_grid: np.ndarray,
    ctx: dict,
) -> np.ndarray:
    """
    参数:
        t_star_grid: shape (n_time, n_angles), 沿倾斜射线路径的累积 t*(t0, θ)
    返回:
        comp_gather: shape (n_time, n_angles), 自校准补偿后的角度道集
    """
```
