# 第六轮｜物理展开逐层横向更新与断层保护

[阶段报告](RESULTS_ZH.md) · [预登记方案](PLAN_ZH.md) · [运行清单](runs.csv) · [89 次指标归档](results/metrics_89.json.gz)

代码继承本仓库第五轮 05_自适应横向与三因素验证_20261225，基于 main 提交 a4a975fdab3c5d130aeb2d2bbdf9d7c5d7f4bbd6。三组均保留 X1 和相同的最终横向损失。POST4 从头训练。M3 在各级中更新，POST4 在末级后连续更新。固定第 100 轮为主评价，模拟原选模仅用于敏感性分析。

**阶段性归档**　420 次计划中完成 89 次后停止。运行 python interim.py 可用归档数据复核统计，不会启动训练。原始 scripts/report.py 与 scripts/publish.py 仅供完整 420 次实验使用。

## 复现

使用 Python 3.12、PyTorch 2.6.0 CUDA 12.4 和 requirements.txt 里的依赖。在本目录用 PowerShell 运行。输入数据、预测数组及检查点放在本地磁盘，未随文档上传。

1. 从 [Zenodo 原始 SEG 数据镜像](https://zenodo.org/records/23469300) 下载 elastic-marmousi-model.tar.gz。数据来自 Martin、Wiley 与 Marfurt 的 [Marmousi2 模型](https://doi.org/10.1190/1.2172306)。转换脚本校验原档 SHA-256 并按仓库 prep_marmousi2_p2.m 对慢度做 10×10 块平均。
2. 在独立环境安装适配的 CUDA PyTorch，然后安装 requirements.txt。将下列示例路径替换为实际工作目录。check_inputs.py 逐字节对照第五轮 6 个观测哈希，跨硬件和 BLAS 实现可能出现浮点末位差异。
3. queue_h.py 逐项调用 run_h.py，在 H0 检查通过后继续运行，自动生成报告。再次执行同一命令可按已完成的拟合恢复，配置变化会阻止沿用旧结果。publish.py 为原作者指定仓库的可选发布工具，不属于复现实验步骤。

~~~powershell
python scripts/prepare.py D:\pcdl6\model.tar.gz
$env:PCDL_AC_MARMOUSI2_MAT="D:\pcdl6\marmousi2_vp_12p5m_full.mat"
$env:PCDL_WORK="D:\pcdl6\runs"
python scripts/check_inputs.py
python -m pytest -q scripts/test_h.py
python scripts/queue_h.py
~~~

## 数据格式

metrics_89.json.gz 解压为 89 项 JSON 数组。row 标识训练工况。metrics 下的 50、100、180、selected 分别保存固定检查点和模拟最佳轮。tile 是主结果，full 为整幅复核，shift 是断层第 100 轮接缝敏感性结果。E_both 在零断距时无定义。失败拾取用 peak_pick_failed 和 n_failed_picks 标记，不能将空值当作零。trace 保存逐轮损失和物理残差。

