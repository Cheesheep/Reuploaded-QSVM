# PROJECT_STATUS

## 项目定位
- 主目标：研究数据重传 QSVM 在医学图像分类中的效果，并与经典方法和量子核基线比较。
- 主实验数据集：`Dataset7 breast ultrasound`
- 快速验证数据集：`UCI breast cancer`

## 当前已完成
- `UCI` 二分类预处理已完成，产物在 `data/processed/uci/pca8/`
- `Dataset7` 患者级预处理已完成，现有产物在 `data/processed/dataset7/cnn_pca8_patient/`
- `Dataset7` `L2/L3/L4` 患者级三分类 RE-QSVM 训练脚本已新增：`src/train/train_reqsvm_multiclass3.py`
- 现有训练入口：
  - `src/train/train_qsvm.py`
  - `src/train/train_baseline_svm.py`
  - `src/train/train_reqsvm_multiclass3.py`
- 现有结果目录：
  - `results/qsvm/`
  - `results/baseline_svm/`
  - `results/qsvm_multiclass3/`

## 当前主线
- 第一优先级：建立仓库内文档和上下文恢复机制
- 第二优先级：排查 `Dataset7` 二分类 QSVM 表现差的原因
- 第三优先级：补齐可复现的经典与量子对比基线
- 第四优先级：扩展患者级多分类任务

## 已确认问题
- 旧版 `README.md` 与当前仓库真实结构不一致
- 标签文件历史命名为 `labels.xlsx.xlsx`，现已统一为 `labels.xlsx`
- 历史 `Dataset7` 元数据中存在 Linux 绝对路径
- 历史代码整体按二分类设计；当前已补充 `L2/L3/L4` 三分类训练与 baseline 对比入口
- `Dataset7` 当前 QSVM 结果几乎退化为全判良性

## 已确认的排障线索
- `UCI` 输入经过 `MinMaxScaler` 映射到 `[0,1]`
- `Dataset7` 当前 PCA8 特征范围与 `UCI` 不一致，需优先复核输入范围与量子编码假设是否匹配
- `Dataset7` 历史 QSVM 结果使用过 `class_weight=None`，需复核类别不平衡影响

## Dataset7 二分类排障结论
- 结论状态：已完成第一轮只读诊断，尚未开始正式代码修复
- 高置信原因 1：`Dataset7` 当前 QSVM 输入范围与量子编码假设不匹配
  - 证据：`UCI train.npz` 范围是 `[0,1]`
  - 证据：`Dataset7 train.npz` 范围约为 `[-16.30, 45.39]`，`val/test` 也明显超出 `[0,1]`
  - 影响：当前 `train_qsvm.py` 使用 `pi * x` 做角度编码，输入尺度失配会显著改变量子态分布
- 高置信原因 2：`Dataset7` 极度类别不平衡，而历史 QSVM 运行使用了 `class_weight=None`
  - 证据：训练集类别分布为 `316 benign / 17 malignant`
  - 证据：历史 QSVM 结果配置中 `class_weight` 为 `None`
  - 影响：当前模型在 train/val/test 上均几乎全判良性，测试集 `tp=0, fn=3`
- 高置信原因 3：当前 `Dataset7` QSVM 核矩阵动态范围明显收缩
  - 证据：`Dataset7 K_train` 整体均值约 `0.0649`，行均值范围约 `0.0510 ~ 0.0764`
  - 证据：对照 `UCI K_train`，整体均值约 `0.6091`，行均值范围约 `0.0151 ~ 0.7596`
  - 影响：核矩阵仍是有效核，但区分度远弱于 `UCI`，容易与类别不平衡叠加后导致决策塌缩

## 待验证假设
- `C=1.0` 对当前核分布可能不合适，但目前证据不足以把它提升为主要原因
- 随机固定 `theta` 可能进一步削弱映射质量，但目前更像次级因素，优先级低于输入范围与类别权重

## 建议的修复优先级
1. 在 `Dataset7` 预处理中补 `MinMaxScaler`，使 QSVM 输入范围与 `UCI` 管线一致
2. 将 `Dataset7` 的 QSVM 默认配置改为 `class_weight=balanced`
3. 在 QSVM 训练前增加输入范围检查与核矩阵诊断输出，避免再次静默产生全负类预测
4. 完成前 3 项后，再做 `C` 和 `k_reupload` 的小范围扫描

## 最近一次重要决策
- 不依赖聊天记忆推进项目，改为依赖仓库内文档恢复上下文
- 新对话统一先读 `AGENTS.md`、`README.md`、`docs/PROJECT_STATUS.md` 和对应任务 brief
- 第一轮实现先完成规范、状态、路径一致性，再推进实验逻辑改动
- `Dataset7` 二分类线程先做只读诊断，再开启独立修复线程实施最小改动

## 下一步
1. 启动 `Dataset7` 二分类修复线程，优先补 `MinMaxScaler` 与 `class_weight=balanced`
2. 为 QSVM 增加输入范围检查和核矩阵诊断输出
3. 修复完成后复跑 `Dataset7` 二分类，并把结果写入 `EXPERIMENT_LOG.md`
## 2026-05-26 - Dataset7 三分类 baseline 状态
- 已新增三分类公共模块：`src/train/multiclass3_common.py`
- 已新增三分类 baseline 入口：
  - `src/train/train_baseline_svm_multiclass3.py`
  - `src/train/train_stdqsvm_multiclass3.py`
  - `src/train/train_reqsvm_multiclass3.py` 已切换为复用统一的患者级切分、预处理和 summary 输出
- 已新增批量运行入口：`scripts/run_dataset7_multiclass_baselines.py`
- 输出目录已分离：
  - `results/baseline_svm_multiclass3/`
  - `results/std_qsvm_multiclass3/`
  - `results/qsvm_multiclass3/`
  - `results/multiclass3_baseline_summary/`
- 已完成 smoke test：
  - `Linear-SVM`、`RBF-SVM`、`标准 QSVM`、`RE-QSVM` 均可在 `seed=42` 下跑通
  - 四个模型在同一 `seed` 下使用一致的患者切分与训练集拟合预处理
  - `标准 QSVM` 与 `RE-QSVM` 的 `K_train` 均已输出对称性和对角线诊断字段
- 当前观察：
  - 单 seed smoke test 中，`RBF-SVM` 与 `RE-QSVM` 的 test `balanced_accuracy` 接近，分别约为 `0.7676` 和 `0.7605`
  - `标准 QSVM` 当前单 seed test `balanced_accuracy` 约为 `0.6084`，后续需要通过多 seed 汇总确认是否稳定偏弱
- 下一步：
  1. 运行 `python scripts/run_dataset7_multiclass_baselines.py --seeds 42,43,44,45,46`
  2. 汇总 `balanced_accuracy`、`macro-F1`、`weighted-F1`、`per-class recall` 的均值与标准差
  3. 根据 5-seed 结果判断 `RBF-SVM`、`标准 QSVM`、`RE-QSVM` 的正式 baseline 排序
