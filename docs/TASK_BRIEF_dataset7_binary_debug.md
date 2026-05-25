# TASK_BRIEF_dataset7_binary_debug

## 任务名称
Dataset7 二分类排障

## 目标
- 定位 `Dataset7` 上 QSVM 几乎全判良性的主要原因
- 给出清晰的原因列表和修复优先级

## 范围
- 复核输入范围
- 复核标签映射
- 复核类别权重
- 复核核矩阵分布与预测类别塌缩

## 输入
- `data/processed/dataset7/cnn_pca8_patient/`
- `results/qsvm/`
- `results/baseline_svm/`

## 输出
- 一份可执行的排障结论
- 后续代码改动的优先级列表

## 验收标准
- 至少确认 1 到 3 个高置信原因
- 能解释当前 QSVM 与 RBF-SVM 结果差异的关键线索

## 非目标
- 不在本任务中完成全部基线扩展
- 不在本任务中开始多分类实现

## 当前状态
- 已完成第一轮只读诊断
- 已确认的高置信原因：
  - 输入范围未对齐 `QSVM` 编码假设
  - `class_weight=None` 与极度类别不平衡叠加
  - 核矩阵动态范围明显收缩
- 下一线程应转入最小修复和复跑验证
