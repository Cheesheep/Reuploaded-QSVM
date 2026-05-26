# Reuploaded-QSVM

## 项目概览
本项目用于研究数据重传 QSVM 在医学图像分类任务中的表现，并与经典 SVM 及量子核基线进行比较。

当前仓库包含两条主线：
- `UCI breast cancer`：小规模验证集，用于快速检查预处理和 QSVM 管线是否正常。
- `Dataset7 breast ultrasound`：主实验数据集，当前重点是患者级特征分类。

## 当前仓库结构
```text
Reuploaded-QSVM/
├─ AGENTS.md
├─ README.md
├─ requirements.txt
├─ docs/
│  ├─ PROJECT_STATUS.md
│  ├─ EXPERIMENT_LOG.md
│  ├─ TASK_BRIEF_docs.md
│  ├─ TASK_BRIEF_dataset7_binary_debug.md
│  ├─ TASK_BRIEF_baselines.md
│  └─ TASK_BRIEF_multiclass.md
├─ data/
│  ├─ raw/
│  │  └─ dataset7_breast_ultrasound/
│  │     ├─ Breast_images/
│  │     └─ labels.xlsx
│  └─ processed/
│     ├─ uci/pca8/
│     └─ dataset7/cnn_pca8_patient/
├─ results/
│  ├─ baseline_svm/
│  ├─ qsvm/
│  └─ qsvm_multiclass3/
└─ src/
   ├─ common/
   ├─ preprocessing/
   └─ train/
```

## 环境依赖
推荐 Python 3.10+。安装依赖：

```bash
pip install -r requirements.txt
```

`Dataset7` 预处理还依赖：
- `torch`
- `torchvision`
- `Pillow`
- `openpyxl`

如果本地环境尚未安装，需要单独补齐。

## 数据与任务
### UCI
- 数据来源：`sklearn.datasets.load_breast_cancer`
- 当前任务：二分类
- 当前处理结果：`data/processed/uci/pca8/`

### Dataset7
- 数据来源：`data/raw/dataset7_breast_ultrasound/`
- 当前主线：患者级乳腺超声分类
- 当前处理结果：`data/processed/dataset7/cnn_pca8_patient/`
- 当前现状：已有二分类预处理、QSVM 训练、经典 SVM 基线，以及 `L2/L3/L4` 患者级三分类 QSVM 训练脚本

## 常用命令
### 1. UCI 预处理
```bash
python src/preprocessing/uci_preprocess.py
```

### 2. Dataset7 预处理
```bash
python src/preprocessing/dataset7_preprocess.py
```

### 3. 经典基线训练
```bash
python src/train/train_baseline_svm.py --data_dir data/processed/dataset7/cnn_pca8_patient
```

### 4. QSVM 训练
```bash
python src/train/train_qsvm.py --data_dir data/processed/dataset7/cnn_pca8_patient --k 1 --class_weight balanced
```

### 5. Dataset7 L2/L3/L4 三分类 RE-QSVM
```bash
python src/train/train_reqsvm_multiclass3.py --k 1 --class_weight balanced
```

## 结果目录说明
- `results/baseline_svm/`：经典基线模型、配置与指标
- `results/qsvm/`：QSVM 核矩阵和摘要结果
- `results/qsvm_multiclass3/`：Dataset7 `L2/L3/L4` 患者级三分类 QSVM 结果

## 当前重点
- 建立仓库内规范与状态文档，确保新对话可以直接恢复上下文
- 排查 `Dataset7` 上 QSVM 退化为“几乎全判良性”的原因
- 补齐经典与量子基线
- 继续完善患者级多分类 baseline 对比与多 seed 汇总

## 新对话启动方式
任何新对话开始时，先阅读以下文件：
- `AGENTS.md`
- `README.md`
- `docs/PROJECT_STATUS.md`
- 对应任务的 `docs/TASK_BRIEF_*.md`

这样可以避免依赖聊天记忆。
