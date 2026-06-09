# EXPERIMENT_LOG

## 记录规则
- 每条记录至少包含：日期、数据集、任务、模型、关键配置、主要结果、结论、是否值得复跑。
- 只记录已经实际跑过或已经确认的重要结论。

## 2026-05-12 - UCI - Binary - QSVM k=1
- 数据集：`UCI breast cancer`
- 任务：二分类
- 模型：数据重传 QSVM
- 关键配置：`k=1`，`exact simulator`
- 结果：测试准确率约 `0.9561`，AUC 约 `0.9937`
- 结论：UCI 上管线可用，说明基础 QSVM 实现能在小数据上工作
- 是否值得复跑：如修改量子核实现或输入预处理，可复跑

## 2026-05-12 - UCI - Binary - QSVM k=2
- 数据集：`UCI breast cancer`
- 任务：二分类
- 模型：数据重传 QSVM
- 关键配置：`k=2`，`exact simulator`
- 结果：测试准确率约 `0.9474`，AUC 约 `0.9831`
- 结论：`k=2` 同样可用，但当前结果未明显优于 `k=1`
- 是否值得复跑：值得，后续可纳入统一实验表

## 2026-05-12 - Dataset7 - Binary - RBF-SVM
- 数据集：`Dataset7`
- 任务：患者级二分类
- 模型：`RBF-SVM`
- 关键配置：`C=1.0`，`gamma=scale`，`class_weight=balanced`
- 结果：测试 `balanced_accuracy` 约 `0.7826`，`sensitivity` 约 `0.6667`
- 结论：当前经典基线至少能识别部分恶性样本
- 是否值得复跑：值得，后续应纳入统一基线比较

## 2026-05-12 - Dataset7 - Binary - Re-upload QSVM
- 数据集：`Dataset7`
- 任务：患者级二分类
- 模型：数据重传 QSVM
- 关键配置：`k=1`，`exact simulator`，`class_weight=None`
- 结果：测试 `balanced_accuracy=0.5`，`sensitivity=0`
- 结论：当前主线存在明显退化，模型几乎全判良性
- 是否值得复跑：必须复跑，但应先完成输入范围、类别权重和核矩阵诊断

## 2026-05-25 - Dataset7 - Binary - Debug Conclusion
- 数据集：`Dataset7`
- 任务：患者级二分类排障
- 对象：现有数据重传 QSVM 与现有 `RBF-SVM` 结果对照
- 已证实事实：
  - `UCI train.npz` 输入范围是 `[0,1]`
  - `Dataset7 train.npz` 输入范围约为 `[-16.30, 45.39]`
  - `Dataset7` 历史 QSVM 配置使用 `class_weight=None`
  - `Dataset7` 训练集类别分布为 `316 benign / 17 malignant`
  - `Dataset7 K_train` 均值约 `0.0649`，明显低于 `UCI K_train` 的约 `0.6091`
- 主要结论：
  - 主要原因 1：输入尺度与 `pi * x` 量子编码假设不匹配
  - 主要原因 2：类别极不平衡而 QSVM 未使用 `class_weight=balanced`
  - 主要原因 3：核矩阵动态范围收缩，叠加不平衡后导致预测塌缩
- 待验证假设：
  - `C=1.0` 可能不适合当前核分布
  - 随机固定 `theta` 可能进一步削弱区分度
- 推荐修复顺序：
  - 先补 `MinMaxScaler`
  - 再切换 `class_weight=balanced`
  - 再补输入检查与核矩阵诊断
  - 最后再考虑扫 `C` 和 `k_reupload`
- 是否值得复跑：值得，且应在完成最小修复后立即复跑

## 2026-05-25 - Dataset7 - Multiclass(L2/L3/L4) - Re-upload QSVM
- 数据集：`Dataset7`
- 任务：患者级三分类，`L2/L3/L4`
- 模型：数据重传 QSVM
- 输入特征：`patient_cnn512_features.npz` 上重新按训练集拟合 `StandardScaler -> PCA(8) -> MinMaxScaler([0,1])`
- 关键配置：`k=1`，`exact simulator`，`C=1.0`，`class_weight=balanced`，`seed=42`
- 数据分布：过滤后患者总数 `473`，其中 `L2=45`、`L3=313`、`L4=115`
- 切分结果：`train=331`，`val=71`，`test=71`
- 主要结果：
  - 训练集：`balanced_accuracy=0.7249`，`macro-F1=0.6335`
  - 验证集：`balanced_accuracy=0.6076`，`macro-F1=0.5459`
  - 测试集：`balanced_accuracy=0.7605`，`macro-F1=0.6889`，`weighted-F1=0.7149`
  - 测试集各类 recall：`L2=0.8571`，`L3=0.6596`，`L4=0.7647`
- 结果目录：`results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k1_C1.0_cw_balanced_20260525_182504/`
- 结论：三分类训练链路已打通，当前配置对 `L2` 与 `L4` 识别较好，`L3` 仍是后续优化重点
- 是否值得复跑：值得，后续可系统比较 `k_reupload`、`C` 和不同特征缩放方案

## 2026-05-26 - Dataset7 - Multiclass(L2/L3/L4) - Baseline Smoke Test
- 数据集：`Dataset7`
- 任务：患者级三分类，`L2/L3/L4`
- 目的：验证新增加的 `Linear-SVM`、`RBF-SVM`、`标准 QSVM`、`RE-QSVM` 训练入口，以及批量汇总脚本是否可运行
- 统一设置：`seed=42`，患者级分层切分，`train/val/test=0.70/0.15/0.15`，训练集拟合 `StandardScaler -> PCA(8) -> MinMaxScaler([0,1])`
- `Linear-SVM`：
  - test `balanced_accuracy=0.7534`
  - test `macro-F1=0.6707`
  - test `weighted-F1=0.7009`
  - test recall：`L2=0.8571`, `L3=0.6383`, `L4=0.7647`
  - 结果目录：`results/baseline_svm_multiclass3/dataset7_L2-L3-L4_linear_svm_C1.0_gammascale_cw_balanced_20260526_132432/`
- `RBF-SVM`：
  - test `balanced_accuracy=0.7676`
  - test `macro-F1=0.6987`
  - test `weighted-F1=0.7283`
  - test recall：`L2=0.8571`, `L3=0.6809`, `L4=0.7647`
  - 结果目录：`results/baseline_svm_multiclass3/dataset7_L2-L3-L4_rbf_svm_C1.0_gammascale_cw_balanced_20260526_132432/`
- `标准 QSVM (ZZFeatureMap, reps=1)`：
  - test `balanced_accuracy=0.6084`
  - test `macro-F1=0.6266`
  - test `weighted-F1=0.7142`
  - test recall：`L2=0.4286`, `L3=0.8085`, `L4=0.5882`
  - kernel 诊断：`symmetry_error_max_abs=1.9984e-15`，`diag_mean≈1.0`
  - 结果目录：`results/std_qsvm_multiclass3/dataset7_L2-L3-L4_stdqsvm_zz_exact_reps1_C1.0_cw_balanced_20260526_132432/`
- `RE-QSVM (k=1)`：
  - test `balanced_accuracy=0.7605`
  - test `macro-F1=0.6889`
  - test `weighted-F1=0.7149`
  - test recall：`L2=0.8571`, `L3=0.6596`, `L4=0.7647`
  - kernel 诊断：`symmetry_error_max_abs=0.0`，`diag_mean≈1.0`
  - 结果目录：`results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k1_C1.0_cw_balanced_20260526_132724/`
- 批量脚本验证：
  - 命令：`python scripts/run_dataset7_multiclass_baselines.py --seeds 42`
  - 聚合结果：`results/multiclass3_baseline_summary/dataset7_L2-L3-L4_baselines_20260526_132833/aggregate_summary.json`
- 结论：
  - 四个三分类入口已打通，且同一 `seed` 下使用一致的患者切分与预处理
  - 当前单 seed smoke test 中，`RBF-SVM` 与 `RE-QSVM` 表现接近，`标准 QSVM` 明显偏弱
  - 以上结果仅用于链路验收；正式 baseline 对比仍需运行 `5` 个 seeds 并汇总均值与标准差

## 2026-05-26 - Dataset7 - Multiclass(L2/L3/L4) - 5-Seed Baseline Comparison
- 数据集：`Dataset7`
- 任务：患者级三分类，`L2/L3/L4`
- 模型：`Linear-SVM`、`RBF-SVM`、`标准 QSVM (ZZFeatureMap, reps=1)`、`RE-QSVM (k=1)`
- 统一设置：`seeds=42,43,44,45,46`，患者级分层切分，`train/val/test=0.70/0.15/0.15`，训练集拟合 `StandardScaler -> PCA(8) -> MinMaxScaler([0,1])`
- 公平性检查：
  - 四个模型在同一 `seed` 下使用完全一致的患者切分；每个 seed 的 split hash 一致
  - `标准 QSVM` 与 `RE-QSVM` 的 `K_train` 均满足近似对称，`diag_mean≈1.0`
- 聚合结果目录：`results/multiclass3_baseline_summary/dataset7_L2-L3-L4_baselines_20260526_153356/`
- `RBF-SVM`：
  - test `balanced_accuracy=0.6826±0.0625`
  - test `macro-F1=0.6299±0.0550`
  - test `weighted-F1=0.6453±0.0617`
  - test recall：`L2=0.7524±0.0873`, `L3=0.5915±0.0983`, `L4=0.7039±0.1137`
- `Linear-SVM`：
  - test `balanced_accuracy=0.6710±0.0689`
  - test `macro-F1=0.6094±0.0707`
  - test `weighted-F1=0.6293±0.0809`
  - test recall：`L2=0.7476±0.1701`, `L3=0.5745±0.1305`, `L4=0.6908±0.1246`
- `RE-QSVM (k=1)`：
  - test `balanced_accuracy=0.6467±0.0887`
  - test `macro-F1=0.5895±0.0890`
  - test `weighted-F1=0.6148±0.0899`
  - test recall：`L2=0.6905±0.1460`, `L3=0.5574±0.1207`, `L4=0.6922±0.0979`
- `标准 QSVM (ZZFeatureMap, reps=1)`：
  - test `balanced_accuracy=0.5643±0.0750`
  - test `macro-F1=0.5586±0.0812`
  - test `weighted-F1=0.6390±0.0687`
  - test recall：`L2=0.4238±0.1582`, `L3=0.6809±0.1211`, `L4=0.5882±0.1028`
- 最佳单次结果：
  - `RBF-SVM` 最佳 seed 为 `42`，test `balanced_accuracy=0.7676`
  - `Linear-SVM` 最佳 seed 为 `43`，test `balanced_accuracy=0.7564`
  - `RE-QSVM` 最佳 seed 为 `42`，test `balanced_accuracy=0.7605`
  - `标准 QSVM` 最佳 seed 为 `45`，test `balanced_accuracy=0.6344`
- 结论：
  - `RBF-SVM` 是当前最强且最稳的经典 baseline，均值上优于 `Linear-SVM`
  - `RE-QSVM` 相比 `标准 QSVM` 有稳定提升，但当前默认配置下尚未追平 `RBF-SVM`
  - `标准 QSVM` 的主要问题是 `L2` recall 偏低；而对 `RBF-SVM`、`Linear-SVM`、`RE-QSVM` 来说，`L3` recall 仍是共同瓶颈
  - 下一步更值得优先做 `RE-QSVM` 的 `k_reupload` / `C` 小范围扫描，而不是继续把当前 `标准 QSVM` 配置当主量子 baseline

## 2026-05-29 - Dataset7 - Multiclass(L2/L3/L4) - RE-QSVM `k_reupload` Scan
- 数据集：`Dataset7`
- 任务：患者级三分类，`L2/L3/L4`
- 模型：`RE-QSVM`
- 目的：在固定 `C=1.0`、`class_weight=balanced`、`seed=42` 的条件下，比较 `k_reupload=1/2/3/4/5` 的单次效果
- 统一设置：
  - 患者级分层切分，`train/val/test=0.70/0.15/0.15`
  - 训练集拟合 `StandardScaler -> PCA(8) -> MinMaxScaler([0,1])`
  - 精确态核矩阵，非 shot 模式
- 公平性检查：
  - `k=1/2/3/4/5` 使用完全一致的 split，`train/val/test=331/71/71`
  - 五次运行的 split hash 一致，均为 `44F44DC18212`
  - `k=2/3/4/5` 的 `K_train` 诊断正常，`symmetry_error_max_abs=0.0`
- 结果目录：
  - `k=2`：`results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k2_C1.0_cw_balanced_20260526_160837/`
  - `k=3`：`results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k3_C1.0_cw_balanced_20260529_155925/`
  - `k=4`：`results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k4_C1.0_cw_balanced_20260529_165854/`
  - `k=5`：`results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k5_C1.0_cw_balanced_20260529_172440/`
- test 指标对比：
  - `k=1`：`balanced_accuracy=0.7605`，`macro-F1=0.6889`，`weighted-F1=0.7149`，recall=`L2 0.8571 / L3 0.6596 / L4 0.7647`
  - `k=2`：`balanced_accuracy=0.7325`，`macro-F1=0.6709`，`weighted-F1=0.7173`，recall=`L2 0.7143 / L3 0.6596 / L4 0.8235`
  - `k=3`：`balanced_accuracy=0.6051`，`macro-F1=0.5667`，`weighted-F1=0.6793`，recall=`L2 0.4286 / L3 0.6809 / L4 0.7059`
  - `k=4`：`balanced_accuracy=0.7257`，`macro-F1=0.6712`，`weighted-F1=0.7576`，recall=`L2 0.5714 / L3 0.7234 / L4 0.8824`
  - `k=5`：`balanced_accuracy=0.7132`，`macro-F1=0.6688`，`weighted-F1=0.7580`，recall=`L2 0.5714 / L3 0.7447 / L4 0.8235`
- val `balanced_accuracy`：
  - `k=1: 0.6076`
  - `k=2: 0.5690`
  - `k=3: 0.6643`
  - `k=4: 0.6202`
  - `k=5: 0.4066`
- 核矩阵观察：
  - `K_train` 均值随 `k` 增大而下降：`k=2: 0.2793`，`k=3: 0.1968`，`k=4: 0.1519`，`k=5: 0.1304`
  - `k=5` 训练指标继续升高，但验证集明显退化，出现更强的过拟合迹象
- 结论：
  - 在当前 `seed=42, C=1.0` 的单次扫描下，`k=1` 仍是最佳 `balanced_accuracy`
  - `k=2` 和 `k=4` 没有超过 `k=1`，但仍保持可比性能，其中 `k=4/5` 的 `weighted-F1` 更高
  - `k=3` 明显退化，主要问题是 `L2` recall 大幅下降到 `0.4286`
  - `k=4/5` 对 `L3/L4` recall 有提升，但以牺牲 `L2` recall 和验证稳定性为代价
  - 仅根据当前单 seed 结果，不足以支持“更大 `k` 一定更优”；后续若继续扫描，优先补 `k=1/2/4` 的多 seed 对比，并联合搜索 `C`
