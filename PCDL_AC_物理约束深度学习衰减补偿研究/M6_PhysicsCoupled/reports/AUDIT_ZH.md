# M6.0 审计
GitHub 默认分支读取时 HEAD 2a7093c，原始基线 1ed17fad。original 内七脚本按 Git blob 核对，报告与 reports/PCDL_AC_TF_JOINTQ_20261226_ZH.md 同 blob 51f22ccc。M56 快照的 metrics、baselines 哈希不同，已取仓库原件，仅写入新目录。原实验 7 项仅 1 通过，M4−M2 在有色组 SNR −0.204 dB，T1 β +0.0094，不能当作 M6 的复测。
 
datasets_multisurvey 按观测 RMS 同除目标、干净衰减和观测。physics_jointq 逐道积分，GPU no_grad 或 NumPy，不能直接反传。首点外推历史只适用于特定假设。五个正频带对数包络、波形和相对时空坐标进入共享编码器。M2 空洞卷积与 SE，M4 瓶颈注意力，跳接解码，多尺度 q_fuse 接 Q 头。原计划与模型 β∈[0.4,6] 一致，config 的 Q 20–150 用于合成。残差头与 Q 头只经共享参数互相影响，t* 由 β 梯形积分导出，无独立头。train_jointq 为 MSE+0.15 L1+0.1 单次时间 FFT 各频点 log 幅度 L1+0.5 SmoothL1(β)+0.5 SmoothL1(100t*)+0.02 双向 TV，Huber 转折0.25。横翻校正 x、极性翻转，AdamW 预热余弦，验证选轮。metrics_jointq 含互相关、频谱、配对统计。run_all_experiments 中预测 Q 插接 ACI2D 属离线对照，块近似、倾角约束和频带保护不参与训练。原 GSLS 用250 Hz，M6 独立显式区分参考频率失配。
 
仓库地震衰减补偿研究下 M5 fd1aa01c 单层瓶颈替换全局/局部开发未过，M5.2 1f9457b9 解耦旁路开发过、确认三门未过，M5.3 3340ea26 物理时间编码变窗 Q 改善但波形下降停止。均读取方案、模型及结果。本机 M54、M55 另有探索性报告，后者完整历史窗改善而标准窗波形退化。M56 审计时在训，不合并成绩。以下新增有界步长物理迭代、梯度路由、机制反事实及母体统计。