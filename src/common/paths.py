# src/common/paths.py
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data roots
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

# UCI paths
UCI_RAW_DIR = RAW_DIR / "uci"
UCI_PROC_DIR = PROCESSED_DIR / "uci" / "pca8"

# CT paths
CT_RAW_DIR = RAW_DIR / "ct"
CT_PROC_DIR = PROCESSED_DIR / "ct"
CT_SPLIT_DIR = CT_PROC_DIR / "splits"
CT_TENSOR_DIR = CT_PROC_DIR / "tensors"


RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# UCI
UCI_PROC_DIR = PROCESSED_DATA_DIR / "uci" / "pca8"

# Dataset7 breast ultrasound
DATASET7_RAW_DIR = RAW_DATA_DIR / "dataset7_breast_ultrasound"
DATASET7_IMAGE_DIR = DATASET7_RAW_DIR / "Breast_images"
DATASET7_MASK_DIR = DATASET7_RAW_DIR / "Breast_mask"
DATASET7_LABEL_XLSX = DATASET7_RAW_DIR / "labels.xlsx"
DATASET7_LABEL_XLSX_LEGACY = DATASET7_RAW_DIR / "labels.xlsx.xlsx"

DATASET7_PROC_DIR = PROCESSED_DATA_DIR / "dataset7" / "cnn_pca8_patient"

RESULTS_DIR = PROJECT_ROOT / "results"

# MedMNIST
MEDMNIST_RAW_DIR = RAW_DATA_DIR / "medmnist"
MEDMNIST_PROC_DIR = PROCESSED_DATA_DIR / "medmnist"
MEDMNIST_RESULTS_DIR = RESULTS_DIR / "medmnist"

def resolve_dataset7_label_xlsx() -> Path:
    if DATASET7_LABEL_XLSX.exists():
        return DATASET7_LABEL_XLSX
    if DATASET7_LABEL_XLSX_LEGACY.exists():
        return DATASET7_LABEL_XLSX_LEGACY
    return DATASET7_LABEL_XLSX

def ensure_dirs():
    for d in [
        DATA_DIR, RAW_DIR, INTERIM_DIR, PROCESSED_DIR,
        UCI_RAW_DIR, UCI_PROC_DIR,
        CT_RAW_DIR, CT_PROC_DIR, CT_SPLIT_DIR, CT_TENSOR_DIR,
        MEDMNIST_RAW_DIR, MEDMNIST_PROC_DIR, MEDMNIST_RESULTS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
