# TASK_BRIEF_medmnist

## 任务名称
MedMNIST 扩展

## 目标
- 在尽量不改现有量子核、编码层、变分层和数据重传核心实现的前提下，把项目从 `Dataset7` 扩展到 `PathMNIST`、`BloodMNIST`、`OrganAMNIST`、`TissueMNIST`、`OCTMNIST`、`DermaMNIST`

## 范围
- 新增 MedMNIST 官方 `train/val/test` 预处理入口，固定使用 `224` 版本图像和 `ResNet18` 提取 `CNN512` 特征
- 新增服务于“官方已分好 split 的图像分类数据”的公共多分类训练模块
- 新增四模型对比入口：`Linear-SVM`、`RBF-SVM`、`标准 QSVM`、`RE-QSVM`
- 首轮所有模型共用同一分层子集，默认预算为 `train/val/test=384/96/192`
- 首轮只要求完整跑通 `DermaMNIST` 单 seed 链路，再复用到其余 `5` 个 MedMNIST 数据集

## 输入
- `data/raw/medmnist/` 下的官方 MedMNIST 数据
- `data/processed/medmnist/<dataset>/resnet18_size224/` 下的官方 split 原始特征

## 输出
- 预处理产物：`train_features.npz`、`val_features.npz`、`test_features.npz`、`split_metadata.csv`、`dataset_info.json`
- 训练结果目录：
  - `results/medmnist/baseline_svm/`
  - `results/medmnist/std_qsvm/`
  - `results/medmnist/reqsvm/`
  - `results/medmnist/summary/`
- 文档回写：`docs/PROJECT_STATUS.md`、`docs/EXPERIMENT_LOG.md`

## 默认接口
- 预处理：
  - `python src/preprocessing/medmnist_preprocess.py --dataset dermamnist --size 224 --batch_size 64 --num_workers 4 --output_dir data/processed/medmnist/dermamnist/resnet18_size224`
- 批量对比：
  - `python scripts/run_medmnist_baselines.py --dataset dermamnist --data_dir data/processed/medmnist/dermamnist/resnet18_size224 --seeds 42 --subset_seed 42 --class_weight balanced --max_train_samples 384 --max_val_samples 96 --max_test_samples 192 --k_reupload 1 --reps 1`

## 验收标准
- `DermaMNIST` 官方 `train/val/test` 三个 split 都能成功下载、读取并提取 `ResNet18` 特征
- 四个模型都能在同一 `subset_seed` 和同一预算下跑通，并写出 `summary.json`、预测文件和对应产物
- 多分类结果至少包含 `balanced_accuracy`、`macro-F1`、`weighted-F1`、`per-class recall`、`confusion_matrix`
- `标准 QSVM` 与 `RE-QSVM` 的核矩阵摘要至少包含 `symmetry_error_max_abs`、`diag_mean`、`matrix_mean`

## 非目标
- 第一轮不直接重构现有 `Dataset7` 训练入口
- 第一轮不一次性跑完 `6` 个数据集的正式多 seed 对比
- 第一轮不更换 `ResNet18` 以外的特征提取器，也不引入新的量子线路结构
