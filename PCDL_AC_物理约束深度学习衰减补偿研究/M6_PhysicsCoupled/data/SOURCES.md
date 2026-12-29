# 研究数据说明

- 训练与验证来自本机 M5.3 诊断数据缓存。合成对照由 scripts/data.py 生成。由公开速度模型派生的 T2 合成数据和下面的两份速度模型保留原授权和署名，详见同目录的 LICENSE 与 README。
- Marmousi-II，Gary S. Martin、Robert Wiley、Kurt J. Marfurt，Copyright 2004 Allied Geophysical Laboratory, University of Houston, TX, USA. [SEG 分发记录](https://doi.org/10.5281/zenodo.23469300)。本实验使用上游抽取并转换为 12.5 m 网格的 P 波速度 MAT 文件，合成时转双程时间、反射率并施加子波、衰减和加噪。随附上游原始 README 与 LICENSE。
- Viking Graben Line 12 初始速度模型，Copyright 2026 Shaowen Wang，源自公共领域的 Mobil AVO Viking Graben Line 12 数据，见 [seismic-benchmark-models](https://huggingface.co/datasets/shaowinw/seismic-benchmark-models)。derived/viking_initial_vp_12.5m.npy 保持原字节，T2b 由同样的合成流程计算。
- 两个模型使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。Volve 只发布计算结果和读取接口，不包含原始地震及井资料。
