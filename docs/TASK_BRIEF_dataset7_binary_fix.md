# TASK_BRIEF_dataset7_binary_fix

## 任务名称
Dataset7 二分类修复

## 目标
- 按排障结论完成最小必要修复
- 复跑 `Dataset7` 二分类 QSVM，验证是否摆脱全判良性

## 优先顺序
1. 在 `Dataset7` 预处理中补 `MinMaxScaler`
2. 将 `Dataset7` 的 QSVM 默认配置切换为 `class_weight=balanced`
3. 为 QSVM 增加输入范围检查和核矩阵诊断输出
4. 完成前 3 项后，再考虑小范围扫描 `C` 和 `k_reupload`

## 输入
- `docs/PROJECT_STATUS.md`
- `docs/EXPERIMENT_LOG.md`
- `docs/TASK_BRIEF_dataset7_binary_debug.md`
- 当前 `Dataset7` 二分类处理后数据与历史结果

## 输出
- 修复后的预处理与训练逻辑
- 一组新的 `Dataset7` 二分类 QSVM 结果
- 更新后的实验记录

## 验收标准
- 新的 `Dataset7` QSVM 训练不再接受超出预期范围的输入
- 新结果至少不再出现 train/val/test 全部 `tp=0` 的塌缩表现
- 新结果和关键配置写回 `EXPERIMENT_LOG.md`

## 非目标
- 不在本任务中补齐所有基线
- 不在本任务中实现多分类
