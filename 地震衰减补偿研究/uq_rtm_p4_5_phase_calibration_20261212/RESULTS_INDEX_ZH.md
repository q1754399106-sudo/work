# 全条件反超与恶化索引

最低值只在非真值对照中比较。组内均值差小于 1e−12 视为同值。完整列及真值对照见 [全方法 CSV](results/summary.csv)。

## 主试验

| 条件 | 最低非真值方法 | 最低 L2 | 低于主方案的方法 | 高于 R0 的方法 |
|---|---|---:|---|---|
| wide | adaptive_guard | 0.49023 | 无 | 无 |
| weak | R0, no_calibration, paired_equiv | 0.28920 | R0, oracle, no_calibration, fused_new, paired_equiv | P43_2, P43_6, instrument, reference, vsp, fused_old, fused_new, union, adaptive_equiv, adaptive_guard |
| zero | R0, P43_2, P43_6, no_calibration, instrument, reference, vsp, fused_old, fused_new, union, paired_equiv, adaptive_equiv, adaptive_guard | 0.28379 | 无 | 无 |
| mismatch | vsp | 0.50517 | oracle, reference, vsp | P43_2, P43_6, instrument |
| confounded | vsp | 0.49925 | oracle, reference, vsp | P43_2, P43_6, instrument |
| delay | P43_2 | 0.46342 | P43_2, oracle, instrument, reference, vsp, fused_new, union | 无 |
| alias | adaptive_guard | 0.46401 | oracle | P43_2, P43_6 |

反超主推与恶化核查。末两列均保留全部反超或劣于 R0 的方法。

## 压力试验

| 条件 | 最低非真值方法 | 最低 L2 | 低于主方案的方法 | 高于 R0 的方法 |
|---|---|---:|---|---|
| t0 | adaptive_equiv, adaptive_guard | 0.46359 | oracle | 无 |
| tm1 | P43_2 | 0.47318 | P43_2, P43_6, oracle, vsp, fused_old, union | 无 |
| tp1 | P43_2 | 0.47091 | P43_2, oracle, fused_old, union | 无 |
| tm2 | P43_2 | 0.46603 | P43_2, oracle, instrument, reference, vsp, fused_new, union | 无 |
| tp2 | P43_2 | 0.46555 | P43_2, oracle, instrument, reference, vsp, fused_new, union | 无 |
| tm4 | P43_2 | 0.47010 | P43_2, oracle, instrument, reference, vsp, fused_new, union | 无 |
| tp4 | P43_2 | 0.46862 | P43_2, oracle, instrument, reference, vsp, fused_new, union | 无 |
| narrow | union | 0.49053 | P43_2, P43_6, oracle, instrument, reference, vsp, fused_old, fused_new, union | 无 |
| broad | P43_2 | 0.52327 | P43_2, oracle | 无 |
| low_noise | P43_2 | 0.27507 | P43_2, oracle | 无 |
| high_noise | P43_2 | 0.59786 | P43_2, P43_6, oracle, instrument, reference, vsp, fused_old, fused_new, union | 无 |
| no_dispersion_spread | P43_2 | 0.46316 | P43_2, oracle, instrument, reference, vsp, fused_new, union | 无 |
| wide_spread | fused_new | 0.50198 | P43_2, reference, vsp, fused_new, union | fused_old |

反超主推与恶化核查。末两列均保留全部反超或劣于 R0 的方法。

## 来源试验

| 条件 | 最低非真值方法 | 最低 L2 | 低于主方案的方法 | 高于 R0 的方法 |
|---|---|---:|---|---|
| wide__independent_anchor | naive_pool | 0.48965 | naive_pool | 无 |
| wide__one_positive | source_policy | 0.49002 | 无 | union, primary_three |
| wide__partial_negative | naive_pool | 0.47970 | naive_pool | 无 |
| wide__shared_positive | anchor_only | 0.49088 | anchor_only, oracle | union, primary_three, naive_pool |
| wide__shared_negative | anchor_only | 0.49088 | anchor_only, oracle | 无 |
| wide__shared_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.52077 | oracle | union, primary_three, naive_pool |
| wide__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.52077 | oracle | union, primary_three, naive_pool |
| wide__missing_precision | naive_pool | 0.49310 | naive_pool, oracle | 无 |
| wide__bad_anchor | R0, no_calibration | 0.52077 | R0, no_calibration, union, primary_three, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| wide__hidden_shared | R0, no_calibration, anchor_only | 0.52077 | R0, no_calibration, anchor_only, oracle | union, primary_three, naive_pool, source_policy |
| weak__independent_anchor | R0, no_calibration | 0.28920 | R0, no_calibration, naive_pool, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| weak__one_positive | R0, no_calibration | 0.28920 | R0, no_calibration, union, primary_three, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| weak__partial_negative | R0, no_calibration, union, primary_three, naive_pool | 0.28920 | R0, no_calibration, union, primary_three, naive_pool, oracle | anchor_only, source_policy |
| weak__shared_positive | R0, no_calibration | 0.28920 | R0, no_calibration, anchor_only, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| weak__shared_negative | R0, no_calibration, union, primary_three, naive_pool | 0.28920 | R0, no_calibration, union, primary_three, naive_pool, oracle | anchor_only, source_policy |
| weak__shared_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.28920 | oracle | union, primary_three, naive_pool |
| weak__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.28920 | oracle | union, primary_three, naive_pool |
| weak__missing_precision | R0, no_calibration | 0.28920 | R0, no_calibration, union, primary_three, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| weak__bad_anchor | R0, no_calibration | 0.28920 | R0, no_calibration, union, primary_three, naive_pool, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| weak__hidden_shared | R0, no_calibration, anchor_only | 0.28920 | R0, no_calibration, union, anchor_only, oracle | union, primary_three, naive_pool, source_policy |
| zero__independent_anchor | R0, no_calibration, union, primary_three, naive_pool, anchor_only, source_policy | 0.28379 | 无 | 无 |
| zero__one_positive | R0, no_calibration, union, primary_three, naive_pool, anchor_only | 0.28379 | R0, no_calibration, union, primary_three, naive_pool, anchor_only, oracle | source_policy |
| zero__partial_negative | R0, no_calibration, union, primary_three, naive_pool, anchor_only, source_policy | 0.28379 | 无 | 无 |
| zero__shared_positive | R0, no_calibration, anchor_only | 0.28379 | R0, no_calibration, anchor_only, oracle | union, primary_three, naive_pool, source_policy |
| zero__shared_negative | R0, no_calibration, union, primary_three, naive_pool, anchor_only, source_policy | 0.28379 | 无 | 无 |
| zero__shared_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.28379 | 无 | union, primary_three, naive_pool |
| zero__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.28379 | 无 | union, primary_three, naive_pool |
| zero__missing_precision | R0, no_calibration, union, primary_three, naive_pool, anchor_only, source_policy | 0.28379 | 无 | 无 |
| zero__bad_anchor | R0, no_calibration | 0.28379 | R0, no_calibration, union, primary_three, naive_pool, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| zero__hidden_shared | R0, no_calibration, anchor_only | 0.28379 | R0, no_calibration, union, anchor_only, oracle | union, primary_three, naive_pool, source_policy |
| mismatch__independent_anchor | source_policy | 0.47782 | oracle | 无 |
| mismatch__one_positive | anchor_only | 0.47835 | anchor_only, oracle | 无 |
| mismatch__partial_negative | naive_pool | 0.47684 | naive_pool, oracle | 无 |
| mismatch__shared_positive | anchor_only | 0.47835 | anchor_only, oracle | union, primary_three, naive_pool |
| mismatch__shared_negative | anchor_only | 0.47835 | anchor_only, oracle | 无 |
| mismatch__shared_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.53058 | oracle | union, primary_three, naive_pool |
| mismatch__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.53058 | oracle | union, primary_three, naive_pool |
| mismatch__missing_precision | naive_pool | 0.48686 | naive_pool, oracle | 无 |
| mismatch__bad_anchor | R0, no_calibration | 0.53058 | R0, no_calibration, union, primary_three, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| mismatch__hidden_shared | R0, no_calibration, anchor_only | 0.53058 | R0, no_calibration, union, anchor_only, oracle | union, primary_three, naive_pool, source_policy |
| confounded__independent_anchor | source_policy | 0.47438 | oracle | 无 |
| confounded__one_positive | anchor_only | 0.47481 | anchor_only, oracle | 无 |
| confounded__partial_negative | naive_pool | 0.47357 | naive_pool, oracle | 无 |
| confounded__shared_positive | anchor_only | 0.47481 | anchor_only, oracle | union, primary_three, naive_pool |
| confounded__shared_negative | anchor_only | 0.47481 | anchor_only, oracle | 无 |
| confounded__shared_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.52801 | oracle | union, primary_three, naive_pool |
| confounded__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.52801 | oracle | union, primary_three, naive_pool |
| confounded__missing_precision | naive_pool | 0.48016 | naive_pool, oracle | 无 |
| confounded__bad_anchor | R0, no_calibration | 0.52801 | R0, no_calibration, union, primary_three, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| confounded__hidden_shared | R0, no_calibration, anchor_only | 0.52801 | R0, no_calibration, union, anchor_only, oracle | union, primary_three, naive_pool, source_policy |
| delay__independent_anchor | union | 0.49152 | union, naive_pool, oracle | 无 |
| delay__one_positive | source_policy | 0.50276 | oracle | 无 |
| delay__partial_negative | source_policy | 0.50271 | oracle | 无 |
| delay__shared_positive | anchor_only | 0.50316 | anchor_only, oracle | union, primary_three, naive_pool |
| delay__shared_negative | anchor_only | 0.50316 | anchor_only, oracle | 无 |
| delay__shared_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.52378 | oracle | union, primary_three, naive_pool |
| delay__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.52378 | oracle | union, primary_three, naive_pool |
| delay__missing_precision | naive_pool | 0.50374 | naive_pool, oracle | 无 |
| delay__bad_anchor | R0, no_calibration | 0.52378 | R0, no_calibration, primary_three, naive_pool, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| delay__hidden_shared | R0, no_calibration, anchor_only | 0.52378 | R0, no_calibration, anchor_only, oracle | union, primary_three, naive_pool, source_policy |
| alias__independent_anchor | naive_pool | 0.46343 | naive_pool, oracle | 无 |
| alias__one_positive | source_policy | 0.46399 | oracle | 无 |
| alias__partial_negative | source_policy | 0.46432 | oracle | 无 |
| alias__shared_positive | anchor_only | 0.46546 | anchor_only, oracle | union, primary_three, naive_pool |
| alias__shared_negative | anchor_only | 0.46546 | anchor_only, oracle | 无 |
| alias__shared_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.52637 | oracle | union, primary_three, naive_pool |
| alias__unknown_no_anchor | R0, no_calibration, anchor_only, source_policy | 0.52637 | oracle | union, primary_three, naive_pool |
| alias__missing_precision | naive_pool | 0.46558 | naive_pool, oracle | 无 |
| alias__bad_anchor | R0, no_calibration | 0.52637 | R0, no_calibration, union, primary_three, naive_pool, oracle | union, primary_three, naive_pool, anchor_only, source_policy |
| alias__hidden_shared | R0, no_calibration, anchor_only | 0.52637 | R0, no_calibration, union, anchor_only, oracle | union, primary_three, naive_pool, source_policy |

反超主推与恶化核查。末两列均保留全部反超或劣于 R0 的方法。
