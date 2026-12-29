# 全条件反超与恶化索引

每个条件列出完整非真值最低方法、低于主方案以及高于 R0 的方法。均值差≤1e−12 视为同值。
全部数值和真值对照见 [方法全表](results/summary.csv)。

## 主试验

| 条件 | 最低非真值方法 | L2 | 反超主方案 | 比 R0 差 |
|---|---|---:|---|---|
| wide | uniform_gain | 0.480981 | union, oracle, P45_no_se, uniform_gain | 无 |
| weak | R0, no_calibration | 0.286308 | R0, P43_6, fused_old, fused_new, no_calibration, oracle, uniform_gain | P43_2, P43_6, fused_old, fused_new, union, adaptive_guard, vsp, instrument, reference, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| zero | R0, P43_6, fused_old, fused_new, union, adaptive_guard, vsp, instrument, reference, no_calibration, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict | 0.284562 | 无 | P43_2 |
| mismatch | vsp | 0.499172 | vsp, reference, oracle, uniform_gain | P43_2, P43_6, instrument |
| confounded | vsp | 0.507902 | vsp, reference, oracle, P45_no_se, uniform_gain | P43_2, P43_6, instrument |
| delay | uniform_gain | 0.468217 | P43_2, oracle, P45_no_se, uniform_gain | 无 |
| alias | uniform_gain | 0.464694 | oracle, uniform_gain | P43_2, P43_6 |

反超主推与恶化核查。逐样本恶化、拒算和误关闭保存在 [失败索引](results/failures.csv.gz)。

## 压力

| 条件 | 最低非真值方法 | L2 | 反超主方案 | 比 R0 差 |
|---|---|---:|---|---|
| t0 | uniform_gain | 0.466874 | oracle, uniform_gain | 无 |
| tm1 | uniform_gain | 0.467800 | P43_2, oracle, P45_no_se, uniform_gain | 无 |
| tp1 | uniform_gain | 0.464358 | oracle, P45_no_se, uniform_gain | 无 |
| tm2 | P43_2 | 0.468031 | P43_2, oracle, P45_no_se, uniform_gain | 无 |
| tp2 | uniform_gain | 0.462772 | oracle, P45_no_se, uniform_gain | 无 |
| tm4 | P43_2 | 0.466028 | P43_2, oracle, P45_no_se, uniform_gain | 无 |
| tp4 | uniform_gain | 0.464997 | P43_2, oracle, P45_no_se, uniform_gain | 无 |
| narrow | union | 0.486888 | P43_2, fused_old, union, oracle, P45_no_se, uniform_gain | 无 |
| broad | uniform_gain | 0.519421 | uniform_gain | 无 |
| low_noise | P43_2 | 0.276065 | P43_2, oracle, sensitivity_strict | 无 |
| high_noise | uniform_gain | 0.586310 | oracle, P45_no_se, uniform_gain | 无 |
| no_dispersion_spread | P43_2 | 0.461449 | P43_2, oracle, P45_no_se, risk_hard | 无 |
| wide_spread | risk_partial | 0.482491 | 无 | instrument |
| narrow_high_noise | uniform_gain | 0.606396 | fused_old, union, oracle, P45_no_se, uniform_gain | instrument |

反超主推与恶化核查。逐样本恶化、拒算和误关闭保存在 [失败索引](results/failures.csv.gz)。

## 来源

| 条件 | 最低非真值方法 | L2 | 反超主方案 | 比 R0 差 |
|---|---|---:|---|---|
| wide__independent_anchor | uniform_gain | 0.480572 | union, naive_pool, oracle, P45_no_se, uniform_gain | 无 |
| wide__one_positive | uniform_gain | 0.481489 | oracle, P45_no_se, uniform_gain | union, primary_three |
| wide__partial_negative | naive_pool | 0.480360 | naive_pool, oracle, P45_no_se, uniform_gain | 无 |
| wide__shared_positive | uniform_gain | 0.482079 | anchor_only, oracle, P45_no_se, uniform_gain, anchor_risk | union, primary_three, naive_pool |
| wide__shared_negative | uniform_gain | 0.481875 | naive_pool, oracle, P45_no_se, uniform_gain, anchor_risk | 无 |
| wide__shared_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.520477 | oracle | union, primary_three, naive_pool |
| wide__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.520477 | oracle | union, primary_three, naive_pool |
| wide__missing_precision | uniform_gain | 0.484152 | naive_pool, oracle, P45_no_se, uniform_gain | 无 |
| wide__bad_anchor | R0, no_calibration | 0.520477 | R0, no_calibration, union, primary_three, naive_pool, oracle, nested_hard, uniform_gain | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| wide__hidden_shared | R0, no_calibration, anchor_only, anchor_risk | 0.520477 | R0, no_calibration, union, anchor_only, oracle, nested_hard, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| wide__partial_anchor_drift | uniform_gain | 0.515054 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, sensitivity_strict, anchor_risk |
| wide__misregistration_5 | R0, no_calibration, anchor_only, anchor_risk | 0.520477 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| wide__misregistration_20 | R0, no_calibration, anchor_only, anchor_risk | 0.520477 | R0, no_calibration, anchor_only, oracle, nested_hard, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| wide__misregistration_50 | R0, no_calibration, anchor_only, anchor_risk | 0.520477 | R0, no_calibration, anchor_only, oracle, nested_hard, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| weak__independent_anchor | R0, no_calibration | 0.286308 | R0, no_calibration, oracle, uniform_gain | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| weak__one_positive | R0, no_calibration | 0.286308 | R0, no_calibration, union, primary_three, oracle, uniform_gain | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| weak__partial_negative | R0, no_calibration, union, primary_three, naive_pool | 0.286308 | R0, no_calibration, union, primary_three, naive_pool, oracle, uniform_gain | anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| weak__shared_positive | R0, no_calibration | 0.286308 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| weak__shared_negative | R0, no_calibration, union, primary_three, naive_pool | 0.286308 | R0, no_calibration, union, primary_three, naive_pool, oracle, uniform_gain | anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| weak__shared_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.286308 | oracle | union, primary_three, naive_pool |
| weak__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.286308 | oracle | union, primary_three, naive_pool |
| weak__missing_precision | R0, no_calibration | 0.286308 | R0, no_calibration, union, primary_three, naive_pool, oracle, uniform_gain | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| weak__bad_anchor | R0, no_calibration | 0.286308 | R0, no_calibration, union, primary_three, naive_pool, oracle, uniform_gain | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| weak__hidden_shared | R0, no_calibration, anchor_only, anchor_risk | 0.286308 | R0, no_calibration, union, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| weak__partial_anchor_drift | R0, no_calibration | 0.286308 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| weak__misregistration_5 | R0, no_calibration, anchor_only, anchor_risk | 0.286308 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| weak__misregistration_20 | R0, no_calibration, anchor_only, anchor_risk | 0.286308 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| weak__misregistration_50 | R0, no_calibration, anchor_only, anchor_risk | 0.286308 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| zero__independent_anchor | R0, no_calibration, union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.284562 | 无 | 无 |
| zero__one_positive | R0, no_calibration, union, primary_three, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.284562 | 无 | naive_pool |
| zero__partial_negative | R0, no_calibration, union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.284562 | 无 | 无 |
| zero__shared_positive | R0, no_calibration, anchor_only, anchor_risk | 0.284562 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| zero__shared_negative | R0, no_calibration, union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.284562 | 无 | 无 |
| zero__shared_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.284562 | 无 | union, primary_three, naive_pool |
| zero__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.284562 | 无 | union, primary_three, naive_pool |
| zero__missing_precision | R0, no_calibration, union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict | 0.284562 | 无 | anchor_only, anchor_risk |
| zero__bad_anchor | R0, no_calibration | 0.284562 | R0, no_calibration, union, primary_three, naive_pool, oracle, uniform_gain | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| zero__hidden_shared | R0, no_calibration, anchor_only, anchor_risk | 0.284562 | R0, no_calibration, union, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| zero__partial_anchor_drift | R0, no_calibration | 0.284562 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| zero__misregistration_5 | R0, no_calibration, anchor_only, anchor_risk | 0.284562 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| zero__misregistration_20 | R0, no_calibration, anchor_only, anchor_risk | 0.284562 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| zero__misregistration_50 | R0, no_calibration, anchor_only, anchor_risk | 0.284562 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| mismatch__independent_anchor | uniform_gain | 0.463433 | oracle, P45_no_se, uniform_gain | 无 |
| mismatch__one_positive | uniform_gain | 0.463793 | oracle, P45_no_se, uniform_gain, anchor_risk | 无 |
| mismatch__partial_negative | P45_no_se | 0.464379 | oracle, P45_no_se, uniform_gain | 无 |
| mismatch__shared_positive | uniform_gain | 0.464686 | oracle, P45_no_se, uniform_gain, anchor_risk | union, primary_three, naive_pool |
| mismatch__shared_negative | uniform_gain | 0.464635 | oracle, P45_no_se, uniform_gain, anchor_risk | 无 |
| mismatch__shared_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.526487 | oracle | union, primary_three, naive_pool |
| mismatch__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.526487 | oracle | union, primary_three, naive_pool |
| mismatch__missing_precision | uniform_gain | 0.472457 | oracle, P45_no_se, uniform_gain | 无 |
| mismatch__bad_anchor | R0, no_calibration | 0.526487 | R0, no_calibration, union, primary_three, oracle, nested_hard, uniform_gain, sensitivity_strict | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| mismatch__hidden_shared | R0, no_calibration, anchor_only, anchor_risk | 0.526487 | R0, no_calibration, union, anchor_only, oracle, nested_hard, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| mismatch__partial_anchor_drift | uniform_gain | 0.480529 | anchor_only, oracle, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool |
| mismatch__misregistration_5 | R0, no_calibration, anchor_only, anchor_risk | 0.526487 | R0, no_calibration, anchor_only, oracle, nested_hard, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| mismatch__misregistration_20 | R0, no_calibration, anchor_only, anchor_risk | 0.526487 | R0, no_calibration, anchor_only, oracle, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| mismatch__misregistration_50 | R0, no_calibration, anchor_only, anchor_risk | 0.526487 | R0, no_calibration, anchor_only, oracle, nested_hard, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| confounded__independent_anchor | uniform_gain | 0.471621 | oracle, P45_no_se, uniform_gain | 无 |
| confounded__one_positive | uniform_gain | 0.471868 | oracle, P45_no_se, uniform_gain | 无 |
| confounded__partial_negative | P45_no_se | 0.472214 | oracle, P45_no_se, uniform_gain | 无 |
| confounded__shared_positive | uniform_gain | 0.472706 | oracle, P45_no_se, uniform_gain, anchor_risk | union, primary_three, naive_pool |
| confounded__shared_negative | uniform_gain | 0.472640 | oracle, P45_no_se, uniform_gain, anchor_risk | 无 |
| confounded__shared_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.532879 | oracle | union, primary_three, naive_pool |
| confounded__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.532879 | oracle | union, primary_three, naive_pool |
| confounded__missing_precision | uniform_gain | 0.480358 | oracle, P45_no_se, uniform_gain | 无 |
| confounded__bad_anchor | R0, no_calibration | 0.532879 | R0, no_calibration, union, primary_three, oracle, nested_hard, uniform_gain, sensitivity_strict | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| confounded__hidden_shared | R0, no_calibration, anchor_only, anchor_risk | 0.532879 | R0, no_calibration, union, anchor_only, oracle, nested_hard, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| confounded__partial_anchor_drift | uniform_gain | 0.489288 | anchor_only, oracle, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool |
| confounded__misregistration_5 | R0, no_calibration, anchor_only, anchor_risk | 0.532879 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| confounded__misregistration_20 | R0, no_calibration, anchor_only, anchor_risk | 0.532879 | R0, no_calibration, anchor_only, oracle, nested_hard, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| confounded__misregistration_50 | R0, no_calibration, anchor_only, anchor_risk | 0.532879 | R0, no_calibration, anchor_only, oracle, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| delay__independent_anchor | uniform_gain | 0.467714 | oracle, P45_no_se, uniform_gain | 无 |
| delay__one_positive | uniform_gain | 0.467910 | oracle, P45_no_se, uniform_gain | 无 |
| delay__partial_negative | uniform_gain | 0.468717 | oracle, P45_no_se, uniform_gain, anchor_risk | 无 |
| delay__shared_positive | uniform_gain | 0.468651 | oracle, P45_no_se, uniform_gain, anchor_risk | union, primary_three, naive_pool |
| delay__shared_negative | uniform_gain | 0.468630 | oracle, P45_no_se, uniform_gain, anchor_risk | 无 |
| delay__shared_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.529228 | oracle | union, primary_three, naive_pool |
| delay__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.529228 | oracle | union, primary_three, naive_pool |
| delay__missing_precision | uniform_gain | 0.472081 | oracle, P45_no_se, uniform_gain | 无 |
| delay__bad_anchor | sensitivity_strict | 0.510509 | R0, no_calibration, primary_three, oracle, uniform_gain, sensitivity_strict | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, anchor_risk |
| delay__hidden_shared | sensitivity_strict | 0.509540 | R0, no_calibration, anchor_only, oracle, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain |
| delay__partial_anchor_drift | sensitivity_strict | 0.477063 | oracle, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool |
| delay__misregistration_5 | sensitivity_strict | 0.528515 | R0, no_calibration, anchor_only, source_policy, oracle, P45_fixed, nested_hard, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain |
| delay__misregistration_20 | sensitivity_strict | 0.525617 | R0, no_calibration, anchor_only, source_policy, oracle, P45_fixed, nested_hard, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain |
| delay__misregistration_50 | sensitivity_strict | 0.520438 | R0, no_calibration, anchor_only, source_policy, oracle, P45_fixed, nested_hard, uniform_gain, sensitivity_strict, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain |
| alias__independent_anchor | uniform_gain | 0.463893 | naive_pool, oracle, uniform_gain | 无 |
| alias__one_positive | uniform_gain | 0.464129 | oracle, uniform_gain | 无 |
| alias__partial_negative | source_policy, P45_fixed, P45_no_se, risk_hard, risk_partial, sensitivity_strict | 0.465055 | oracle | 无 |
| alias__shared_positive | uniform_gain | 0.465096 | anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool |
| alias__shared_negative | uniform_gain | 0.465153 | anchor_only, oracle, uniform_gain, anchor_risk | 无 |
| alias__shared_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.528720 | oracle | union, primary_three, naive_pool |
| alias__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk | 0.528720 | oracle | union, primary_three, naive_pool |
| alias__missing_precision | naive_pool | 0.466725 | naive_pool, oracle, uniform_gain | 无 |
| alias__bad_anchor | R0, no_calibration | 0.528720 | R0, no_calibration, union, primary_three, naive_pool, oracle, nested_hard, uniform_gain | union, primary_three, naive_pool, anchor_only, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict, anchor_risk |
| alias__hidden_shared | R0, no_calibration, anchor_only, anchor_risk | 0.528720 | R0, no_calibration, union, anchor_only, oracle, nested_hard, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| alias__partial_anchor_drift | uniform_gain | 0.482361 | anchor_only, oracle, nested_hard, uniform_gain, anchor_risk | union, primary_three, naive_pool |
| alias__misregistration_5 | R0, no_calibration, anchor_only, anchor_risk | 0.528720 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| alias__misregistration_20 | R0, no_calibration, anchor_only, anchor_risk | 0.528720 | R0, no_calibration, anchor_only, oracle, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |
| alias__misregistration_50 | R0, no_calibration, anchor_only, anchor_risk | 0.528720 | R0, no_calibration, anchor_only, oracle, nested_hard, uniform_gain, anchor_risk | union, primary_three, naive_pool, source_policy, P45_fixed, P45_no_se, nested_hard, risk_hard, risk_partial, uniform_gain, sensitivity_strict |

反超主推与恶化核查。逐样本恶化、拒算和误关闭保存在 [失败索引](results/failures.csv.gz)。
