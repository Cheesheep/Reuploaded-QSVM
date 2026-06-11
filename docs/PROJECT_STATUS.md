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
- 已完成 `5` 个 seeds 正式汇总：
  - 命令：`python scripts/run_dataset7_multiclass_baselines.py --seeds 42,43,44,45,46`
  - 汇总目录：`results/multiclass3_baseline_summary/dataset7_L2-L3-L4_baselines_20260526_153356/`
  - 四个模型在每个 seed 下都使用完全一致的患者级切分；`train/val/test` 均为 `331/71/71`
  - `标准 QSVM` 与 `RE-QSVM` 的 `K_train` 诊断正常，`symmetry_error_max_abs` 约为 `0~2e-15`，`diag_mean≈1.0`
- 5-seed test 汇总：
  - `RBF-SVM`：`balanced_accuracy=0.6826±0.0625`，`macro-F1=0.6299±0.0550`，`weighted-F1=0.6453±0.0617`
  - `Linear-SVM`：`balanced_accuracy=0.6710±0.0689`，`macro-F1=0.6094±0.0707`，`weighted-F1=0.6293±0.0809`
  - `RE-QSVM`：`balanced_accuracy=0.6467±0.0887`，`macro-F1=0.5895±0.0890`，`weighted-F1=0.6148±0.0899`
  - `标准 QSVM`：`balanced_accuracy=0.5643±0.0750`，`macro-F1=0.5586±0.0812`，`weighted-F1=0.6390±0.0687`
- 当前结论：
  - 最佳经典 baseline 是 `RBF-SVM`，均值上稳定优于 `Linear-SVM`
  - `RE-QSVM` 明显优于 `标准 QSVM`，说明数据重传核相对固定量子特征映射有有效增益
  - 但在当前默认配置下，`RE-QSVM` 的 5-seed 平均结果仍低于 `RBF-SVM`，且波动更大
  - 对 `Linear-SVM`、`RBF-SVM`、`RE-QSVM` 而言，`L3` 的 recall 均值最低，是当前主要瓶颈类别；`标准 QSVM` 的主要短板则是 `L2` recall 明显偏低
- 建议的下一步：
  1. 以 `RBF-SVM` 作为正式经典强基线，后续所有量子模型都默认与它对比
  2. 优先针对 `RE-QSVM` 做小范围超参数扫描，先看 `k_reupload` 和 `C`
  3. 若要继续补量子基线，再考虑 `标准 QSVM` 的 feature map 或 `reps` 变体，而不是继续沿用当前单一 `ZZFeatureMap(reps=1)` 配置

## 2026-05-29 - Dataset7 三分类 `RE-QSVM` 重传次数扫描
- 已完成 `seed=42`、`C=1.0`、`class_weight=balanced` 下的 `k_reupload=1/2/3/4/5` 单次扫描
- 结果目录：
  - `results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k2_C1.0_cw_balanced_20260526_160837/`
  - `results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k3_C1.0_cw_balanced_20260529_155925/`
  - `results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k4_C1.0_cw_balanced_20260529_165854/`
  - `results/qsvm_multiclass3/dataset7_L2-L3-L4_reqsvm_exact_k5_C1.0_cw_balanced_20260529_172440/`
- 公平性确认：
  - `k=1/2/3/4/5` 使用完全一致的患者级切分，`train/val/test=331/71/71`
  - split hash 一致，均为 `44F44DC18212`
- 单次 test 结果：
  - `k=1`：`balanced_accuracy=0.7605`，`macro-F1=0.6889`
  - `k=2`：`balanced_accuracy=0.7325`，`macro-F1=0.6709`
  - `k=3`：`balanced_accuracy=0.6051`，`macro-F1=0.5667`
  - `k=4`：`balanced_accuracy=0.7257`，`macro-F1=0.6712`
  - `k=5`：`balanced_accuracy=0.7132`，`macro-F1=0.6688`
- 当前结论：
  - 在当前单 seed 配置下，`k=1` 仍然最好，暂未观察到更大 `k` 带来的稳定收益
  - `k=3` 退化最明显；`k=4/5` 虽然提升了 `L3/L4` recall，但伴随 `L2` recall 下滑和更强的验证集波动
  - 后续如果继续扫参，应优先保留 `k=1/2/4`，并与 `C` 联合做小范围多 seed 验证

## 2026-06-09 - MedMNIST 扩展首轮状态
- 已完成新的 MedMNIST 链路实现，且未改动现有 `Dataset7` 主线训练入口：
  - `src/preprocessing/medmnist_preprocess.py`
  - `src/train/medmnist_common.py`
  - `src/train/train_baseline_svm_medmnist.py`
  - `src/train/train_stdqsvm_medmnist.py`
  - `src/train/train_reqsvm_medmnist.py`
  - `scripts/run_medmnist_baselines.py`
- 路径与依赖已补齐：
  - `requirements.txt` 已新增 `medmnist`
  - `src/common/paths.py` 已新增 `MEDMNIST_RAW_DIR`、`MEDMNIST_PROC_DIR`、`MEDMNIST_RESULTS_DIR`
- 已验证 `DermaMNIST` 官方 `224` 预处理链路：
  - 命令：`python src/preprocessing/medmnist_preprocess.py --dataset dermamnist --size 224 --batch_size 64 --num_workers 4 --output_dir data/processed/medmnist/dermamnist/resnet18_size224`
  - 输出目录：`data/processed/medmnist/dermamnist/resnet18_size224/`
  - 官方 split 数量：`train=7007`、`val=1003`、`test=2005`
  - 产物已包含 `train_features.npz`、`val_features.npz`、`test_features.npz`、`split_metadata.csv`、`dataset_info.json`
- 已验证 `DermaMNIST` 首轮四模型公平对比链路：
  - 命令：`python scripts/run_medmnist_baselines.py --dataset dermamnist --data_dir data/processed/medmnist/dermamnist/resnet18_size224 --seeds 42 --subset_seed 42 --class_weight balanced --max_train_samples 384 --max_val_samples 96 --max_test_samples 192 --k_reupload 1 --reps 1`
  - 汇总目录：`results/medmnist/summary/dermamnist_size224_baselines_20260609_191545/`
  - 四个模型共用同一分层子集，`train/val/test=384/96/192`
  - 复算 `subset_indices` hash 一致，均为 `c5cf754961b2`
  - `标准 QSVM` 与 `RE-QSVM` 的 `K_train` 诊断正常，`symmetry_error_max_abs` 分别为 `1.33e-15` 与 `0.0`，`diag_mean≈1.0`
- 首轮单 seed test 结果：
  - `Linear-SVM`：`balanced_accuracy=0.3883`，`macro-F1=0.1880`，`weighted-F1=0.4098`
  - `RBF-SVM`：`balanced_accuracy=0.4479`，`macro-F1=0.3174`，`weighted-F1=0.5787`
  - `标准 QSVM`：`balanced_accuracy=0.2641`，`macro-F1=0.2359`，`weighted-F1=0.5750`
  - `RE-QSVM`：`balanced_accuracy=0.4514`，`macro-F1=0.2905`，`weighted-F1=0.5437`
- 当前结论：
  - MedMNIST 新链路已经可复用、可批跑、可复现实验，首轮 `DermaMNIST` 已完整跑通
  - 在当前单 seed、同子集设置下，`RE-QSVM` 的 `balanced_accuracy` 略高于 `RBF-SVM`，但 `macro-F1` 与 `weighted-F1` 仍落后
  - `标准 QSVM` 在当前 `ZZFeatureMap(reps=1)` 默认配置下明显偏弱
  - 以上仅是单 seed 验证结果，不能直接作为正式结论
- 建议的下一步：
  1. 沿用同一链路扩展到 `PathMNIST`、`BloodMNIST`、`OrganAMNIST`、`TissueMNIST`、`OCTMNIST`
  2. 对 `DermaMNIST` 先补多 seed 对比，再决定是否扩大预算或扫描 `C` / `k_reupload`
  3. 后续正式论文结论优先报告多 seed 均值与方差，不用当前单次结果替代
## 2026-06-11 - MedMNIST 九组合单 seed suite 已完成
- 已新增统一批量入口：`scripts/run_medmnist_suite.py`
- 已完成九个 MedMNIST 目标组合的四模型 `test accuracy` 汇总：
  - `dermamnist_224`
  - `bloodmnist_224`
  - `organamnist_224`
  - `octmnist_128`
  - `octmnist_224`
  - `pathmnist_64`
  - `pathmnist_224`
  - `tissuemnist_64`
  - `tissuemnist_224`
- 统一配置固定为：
  - `seed=42`
  - `subset_seed=42`
  - `train/val/test=384/96/192`
  - `class_weight=balanced`
  - `reps=1`
  - `k_reupload=1`
- 复用与补跑情况：
  - 复用旧汇总：`dermamnist_224`、`pathmnist_64`
  - 复用旧特征：`bloodmnist_224`、`organamnist_224`、`octmnist_128/224`、`pathmnist_224`、`tissuemnist_64`
  - 唯一新增预处理：`tissuemnist_224`，并按要求使用 `--num_workers 0`
- 主要产物：
  - suite 目录：`results/medmnist/summary/medmnist_suite_20260611_115559/`
  - 对比表：`results/medmnist/summary/medmnist_suite_20260611_115559/test_accuracy_comparison.csv`
  - Markdown 表：`results/medmnist/summary/medmnist_suite_20260611_115559/test_accuracy_comparison.md`
  - 来源清单：`results/medmnist/summary/medmnist_suite_20260611_115559/summary_sources.json`
- 当前单 seed `test accuracy` 结果：
  - `dermamnist_224`：`0.3229 / 0.5104 / 0.5208 / 0.4740`
  - `bloodmnist_224`：`0.6250 / 0.6875 / 0.6406 / 0.6458`
  - `organamnist_224`：`0.6875 / 0.6823 / 0.6562 / 0.6719`
  - `octmnist_128`：`0.5521 / 0.5469 / 0.4427 / 0.5365`
  - `octmnist_224`：`0.5573 / 0.5156 / 0.5260 / 0.5365`
  - `pathmnist_64`：`0.7969 / 0.7865 / 0.7344 / 0.7552`
  - `pathmnist_224`：`0.6615 / 0.6458 / 0.6042 / 0.6510`
  - `tissuemnist_64`：`0.3698 / 0.4167 / 0.3281 / 0.4010`
  - `tissuemnist_224`：`0.3438 / 0.4062 / 0.3229 / 0.3698`
  - 顺序统一为：`Linear-SVM / RBF-SVM / 标准 QSVM / RE-QSVM`
- 当前观察：
  - `Linear-SVM` 在 `organamnist_224`、`octmnist_128`、`octmnist_224`、`pathmnist_64`、`pathmnist_224` 上取得最高 `test accuracy`
  - `RBF-SVM` 在 `bloodmnist_224`、`tissuemnist_64`、`tissuemnist_224` 上取得最高 `test accuracy`
  - `标准 QSVM` 仅在 `dermamnist_224` 上取得最高 `test accuracy`
  - 当前小预算下，原始尺寸更大并不保证更高 `test accuracy`；`pathmnist_64 > pathmnist_224`，`tissuemnist_64 > tissuemnist_224`
- 限制说明：
  - 以上仅为单 seed、小预算 smoke-test 对比，不应当作正式论文结论
  - 正式结论仍应优先补多 seed 均值与标准差，而不是直接放大解释当前单次结果
- 建议的下一步：
  1. 在九个目标组合上补 `5` 个 seeds 的统一对比
  2. 先以当前更强的经典 baseline 为锚点，再决定哪些数据集值得继续扫描 `C` 或 `k_reupload`
  3. 若继续分析尺寸效应，应把 `64/128/224` 的差异与多 seed 波动一起看，避免过度解读当前单次结果
