# 地震衰减补偿 P4 实验包

先读 RESULTS_ZH.md。所有新实验均为事后补充，原始 P3 文件保留。MATLAB 原生复验只针对 P3 合成算子。P4.1、P4.2、P4.3 格点、配对路径和随机数不同，不能合并为一次确认性检验。

## 复跑

1. MATLAB R2024b 在新目录放入单个 p4_native.m 后运行。程序自动建立 results 文件夹。已存在结果时会跳过，不覆盖归档。原生复跑中正演约定不变，唯一补偿改动是对合成滤波器取复共轭。
2. 从完整包根目录运行 python scripts/audit_report_integrity.py，然后运行 python scripts/native_report.py。前者校验全部原始输出、P3 数值复现与幅度不变性，后者生成中文报告。results/p3_reference.json 截自仓库 2f832e5 的 rev_a2_factorial_and_sigmaq.json，字段为 synthetic_mc_2000trials。
3. P4.1 用 Python 3.12、NumPy 2.3.5 运行 scripts/experiment.py。脚本会重写本目录同名合成结果，应在副本上执行。scripts/review_p3.py --fetch 仅在缺少 P3 本地资料时从固定 GitHub 提交获取并校验输入。可选 --matlab 指向新的空目录生成原始回放。主入口 p4_native.m 已自包含，无需此步骤。
4. 使用 Node.js 运行 scripts/p42.js 或 scripts/p43.js，标准输出为二维数组，列顺序同 results/p42.csv 和 results/p43.csv。Node 24.24 对两组汇总复算的最大绝对差不超过 2.3×10⁻¹⁶。

## 判读

P4.1 参照 PLAN_ZH.md。results/estimators.csv 含全部 90 行，decisions.csv 含全部 660 行，p3_folds.csv 含全部 32 折。相位试验以外的多路径估计仍有失配风险，尤其是短路径频谱漂移。E4 需要额外观测，不能把改善全归给拟合器。双路径在模拟中共享反射序列，属于理想化条件。

P4.2 和 P4.3 的方法编号依次为 0 不补偿、1 双路径加稳定逆、2 加入噪声功率约束、3 加强逆 Q 下限、4 再检查第三路径、5 在 3 上增加相位检查、6 同时使用两项检查。方法 5 和 6 仅在 P4.3 使用。第九块为独立留出，评价目标保留共同多次波。P4.3 的弱衰减及多路径共同幅相偏差仍有失败案例。结果仅在合成环境中成立。
