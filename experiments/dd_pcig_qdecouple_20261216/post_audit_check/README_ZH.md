# 后审复核脚本（非生产代码，非新实验）

同种子复现核查，不导入执行端任何代码。依赖 `review_probe_v3/pk.py`、`pk3.py` 与只读的 `bridge_theory.py`。

- `recalc`：从 `per_seed.npz` 重算 `t_cal`、18 条门控、1772 行。
- `resim`：重算 DEV 1000 种子和 CONFIRM 30 个抽查种子。
- `well`：从原始 LAS 重做测井检查 W（LAS 不上传）。
- `report`：报告表格与 JSON 逐格比对，并提取不利结果。
- `s5check`、`s5check_p0weight`：重建 S5 失败版，定位两处缺陷。
- `g9`、`extra`：排列位次、W 描述项与归因统计。
