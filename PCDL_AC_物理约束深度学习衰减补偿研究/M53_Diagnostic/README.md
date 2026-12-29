# M5.3 诊断修订版

从 [3340ea2](https://github.com/q1754399106-sudo/work/tree/3340ea26a60a925f4495981665f887e619807a26/地震衰减补偿研究/pcdl_ac_m53_phystime_pilot_20261227) 提取训练、生成与评价所需代码。这里的 baseline_1ed17fad 是本地可修改副本。原试验的冻结清单与结论不适用于这个目录。

## 使用

在当前目录使用装有 NumPy、SciPy、PyTorch 和 pytest 的 Python。以下数据和权重路径为示例，未包含原始训练集、检查点或 M5.2 仓库。默认 CPU，可加 --device cuda。

~~~powershell
python -m pytest -q
python scripts/diagnose.py eval model.pt S3_Shifted_026s.npz result.json --aci
python scripts/diagnose.py eval model.pt S3_Shifted_026s.npz relative.json --relative-input
python scripts/diagnose.py train train.npz val.npz runs
python scripts/diagnose.py train train.npz val.npz runs --stop-decoder
~~~

评价使用原始 NPZ 和同目录配套的 <文件主名>_meta.json。旧移窗文件依靠元数据读取起点。M5.2 检查点需加 --m52-root 指向包含 scripts/m52_models.py 的目录。训练仅接受标准零起点数据，两个训练命令使用相同默认种子 61001，分别保存检查点和日志。

## 指标与边界

- 与 Wang 正演保持一致，将窗前 Q 近似为窗首 Q。绝对 t* 等于窗内积分加 t_start / Q[0]。这是合成模型假设，不能恢复真实未知的窗前历史。tstar_rmse_ms 和 tstar_absolute_rmse_ms 采用绝对值口径，tstar_window_rmse_ms 对应历史窗内口径。新探针放在单独的 time_ood_72_absolute_v2 目录。旧文件无需重生成即可评价。
- --aci 保留原 snr_full，另报预测 Q 和真值 Q 分别输入 ACI2D 的 aci_pred_snr_db 与 aci_oracle_snr_db。两路沿用相同自适应正则规则，实际 mu 可能不同，逐样本记录。真值仅用于合成诊断。求解未收敛会报错。该路径为独立后处理，不参与反向传播。
- --relative-input 仅把共享输入时间通道换回相对坐标，保留瓶颈位置编码。用于同一检查点的推理敏感性分析。
- --stop-decoder 仅阻断 Q 损失经 d0 回传至波形解码器。保持共享编码器，每轮首批记录 first_batch_shared_grad_cosine，负值只反映该批梯度方向。对照需要重新训练。
- CPU 回归使用合成数据，包含单轮训练与移窗探针生成。原始研究性能尚未复测。
