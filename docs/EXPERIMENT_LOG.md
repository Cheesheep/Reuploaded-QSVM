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
