# 交付压缩包与图件（2026-10-21 至 10-23）

早期各阶段打包的方法、结果和图件，按原样保存，没有重新打包。2026-12-16 从研究根目录移到本文件夹，文件内容未变（Git LFS 对象相同）。较大的文件用 Git LFS 保存，需要实际内容时在仓库根目录执行 `git lfs pull`。

| 文件 | 对应阶段 |
|---|---|
| `original_fixed_split_method_20261022.zip` | 最初分步法 |
| `p1_fixed_20261021.zip`、`p1_guarded_20261021.zip`、`p1_complete_20261021_results_full_20261021T145453Z.zip` | P1 各版本 |
| `new_joint_method_complete_20261022.zip`、`joint_refactor_20261022_results.zip`、`fixed_vs_new_gathers_comparison_20261022.zip` | 联合正则阶段 |
| `changed_models_comparison_20261023.zip`、`complex_fieldlike_comparison_20261023.zip`、`original_models_20261023.zip`、`avo_comparison_20261023.zip`、`optimized_seismic_method_20261023.zip`、`optimized_seismic_experiments_20261023.zip`、`experiment_results.pdf` | 复杂模型阶段 |
| `denoise_and_real_seismic_20261023.zip`、`field_pilot_20261023.zip`、`q_reference_data_20261023.zip`、`q_supported_trial_20261023.zip`、`q_trial.pdf` | 去干扰与实测 |
| `q_error_stability_20261023.zip`、`q_error_gathers_20261023.zip`、`q_stability.pdf`、`dense_gathers_hd_20261023.zip` | Q 误差稳定性与图件 |
| `q_identifiable_cluster_experiment_20261023.zip`、`q_output_trust_experiment_20261023.zip`、`soft_refit_results_20261023.zip` | 反射簇、信赖域、软收缩 |
| `UPLOAD_MANIFEST_20261023.csv` | 10-23 研究快照的文件清单（路径相对于当时的研究根目录，即上一级文件夹；清单里的压缩包当时位于根目录） |

两轮实验的输入准备脚本 `prepare_changed_models.py`、`prepare_soft_trial.py` 仍留在上一级目录，因为它们按原工作区的相对路径写成。

各实验目录里的打包脚本（如 `changed_models_comparison_20261023/scripts/package_results.py`）和 `DELIVERY_CHECK.json` 仍按旧位置写作 `ROOT.parent/<名称>.zip`。这些脚本属于冻结记录，没有改动；如果重新运行，压缩包会生成在研究根目录，需要手动移到本文件夹。
