# AGENTS.md

## 项目目标
- 本项目用于研究数据重传 QSVM 在医学图像分类中的效果。
- 当前主实验数据集是 `Dataset7 breast ultrasound`。
- `UCI breast cancer` 仅用于快速验证预处理和 QSVM 管线。

## 协作方式
- 主对话负责规划、审查和优先级调整。
- 执行对话只处理单一任务。
- 新对话开始前，先阅读 `AGENTS.md`、`README.md`、`docs/PROJECT_STATUS.md` 和对应 `TASK_BRIEF`。

## 目录约定
- `src/` 放核心实现。
- `scripts/` 只放命令入口。
- `docs/` 放项目状态、实验记录和任务说明。
- `data/raw/` 放原始数据，不随意改动。
- `data/processed/` 放预处理产物。
- `results/` 放实验输出，不混入源码目录。

## 数据规则
- `Dataset7` 标签文件统一使用 `data/raw/dataset7_breast_ultrasound/labels.xlsx`。
- 若需要兼容旧文件名，只能作为读取兜底，不再作为主路径。
- 预处理必须避免数据泄漏：`scaler`、`PCA`、`MinMax` 只允许在训练集上拟合。
- 患者级任务必须按患者切分，不能按图像随机切分。

## 路径与兼容
- 代码中优先使用 `pathlib.Path`。
- 新生成的 CSV/JSON 优先保存相对路径，不保存特定机器的绝对路径。
- Windows 和 Linux 都应能读取相同的项目结构。

## 实验规范
- 二分类主线默认任务是 `0=benign, 1=malignant`。
- 多分类当前默认任务为 `level 2/3/4` 患者级三分类；`level 3/4/5` 作为后续探索方向单独记录。
- 所有实验结果必须记录数据集、任务、输入特征、模型配置、随机种子和评估指标。
- 结果文件统一写入 `results/`，不覆盖历史结果。

## 指标优先级
- 二分类优先报告：`balanced_accuracy`、`sensitivity`、`specificity`、`F1`、`AUC`。
- 多分类优先报告：`balanced_accuracy`、`macro-F1`、`weighted-F1`、`per-class recall`。
- 不允许只根据 `accuracy` 下结论。

## 代码修改规则
- 改动前先确认当前文件是否已有用户修改。
- 不删除用户已有结果文件，除非用户明确要求。
- 小步提交思路：先修规范和可复现性，再改实验逻辑，再扩展任务。
- 保持脚本入口可运行，避免只改库函数不改命令入口。

## 验证要求
- 每次改动后至少执行与改动相关的最小验证。
- 如果无法运行验证，必须在回复和文档中说明原因。
- 对重大实验结论，必须写回 `docs/PROJECT_STATUS.md` 或 `docs/EXPERIMENT_LOG.md`。

## 禁止事项
- 不要把临时任务写进 `AGENTS.md`。
- 不要在未确认前批量改写历史结果文件。
- 不要在存在类别不平衡时仅凭单一指标比较模型。
- 不要混用二分类和多分类输出目录。
