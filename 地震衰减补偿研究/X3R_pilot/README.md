# X3-R 复现实验

[实验设计](PLAN.md) · [结果](RESULTS.md) · [逐种子记录](scores.csv)

运行环境为 Windows、Python 3.12、PyTorch 2.6.0+cu124，模型实际在 CPU 计算。脚本沿用第六轮源码的独立副本。使用含有第六轮依赖及 matplotlib 的环境，从本目录依次运行。完整测试采用三个进程，每种子一个进程，也可以按以下方式串行复现。

~~~powershell
$py = 'D:\pcdl6\env\Scripts\python.exe'
& $py scripts/check.py
foreach ($seed in 61001,61002,61003) { & $py -u scripts/pilot.py $seed }
& $py scripts/replay.py
& $py scripts/summary.py
~~~

pilot 默认跳过已有 JSON 的拟合。重新训练请将 scripts、runs.csv 和 config.json 复制到新目录再运行，避免覆盖记录。只复核已有权重可从 replay 开始。run_h.py 用于复用第六轮打分函数，本实验入口为 pilot.py。脚本中的 GPU 配置来自原工程，不会要求 GPU 训练。

## 检查清单
- scripts/pilot.py 内 reliability 计算路径可靠性。scripts/models.py 的 bias_map 在 Softmax 前执行逐道偏置，沿用原位置偏置、边界约定和门控。scripts/trainers.py 将同一固定图传给四层。
- scripts/check.py 校验零偏置等价、正负阶跃路径、自身通道、零相干回退、归一化和梯度有限。
- scripts/replay.py 从观测重建偏置并加载检查点，验证原始保存的浮点预测，额外计算固定权重加偏置的反事实。没有把这组计入训练次数。
- out 内 pt 为第 30 轮权重，npy 为同轮预测，json 为模型指标和训练摘要。复算需要使用同一观测生成偏置，权重文件不包含偏置图。
- 第三轮与第四轮历史报告分别见 [架构选拔](https://github.com/q1754399106-sudo/work/blob/main/reports/PCDL_AC_COMBO_SEARCH_20261224_ZH.md) 和 [大规模验证](https://github.com/q1754399106-sudo/work/blob/main/reports/PCDL_AC_LARGE_SCALE_20261225_ZH.md)。
