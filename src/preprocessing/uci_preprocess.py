# src/preprocessing/uci_preprocess.py
import argparse
import json
import sys
import joblib
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import UCI_PROC_DIR, ensure_dirs

@dataclass
class UCIConfig:
    seed: int = 42
    test_size: float = 0.2
    val_size: float = 0.2      # overall val ratio
    pca_dim: int = 8
    minmax_range: tuple = (0.0, 1.0)

def preprocess_uci(cfg: UCIConfig):
    ensure_dirs()

    X, y = load_breast_cancer(return_X_y=True)

    # split: train_val / test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.seed, stratify=y
    )

    # split: train / val  (val from train_val)
    val_ratio_in_train_val = cfg.val_size / (1.0 - cfg.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_ratio_in_train_val,
        random_state=cfg.seed,
        stratify=y_train_val
    )

    # 1) Standardization (fit on train only)
    scaler_std = StandardScaler()
    X_train_std = scaler_std.fit_transform(X_train)
    X_val_std = scaler_std.transform(X_val)
    X_test_std = scaler_std.transform(X_test)

    # 2) PCA (fit on train only)
    pca = PCA(n_components=cfg.pca_dim, random_state=cfg.seed)
    X_train_pca = pca.fit_transform(X_train_std)
    X_val_pca = pca.transform(X_val_std)
    X_test_pca = pca.transform(X_test_std)

    # 3) MinMax to [0,1] (fit on train only)
    scaler_mm = MinMaxScaler(feature_range=cfg.minmax_range)
    X_train_q = scaler_mm.fit_transform(X_train_pca)
    X_val_q = scaler_mm.transform(X_val_pca)
    X_test_q = scaler_mm.transform(X_test_pca)

    # save arrays
    np.savez(UCI_PROC_DIR / "train.npz", X=X_train_q, y=y_train)
    np.savez(UCI_PROC_DIR / "val.npz", X=X_val_q, y=y_val)
    np.savez(UCI_PROC_DIR / "test.npz", X=X_test_q, y=y_test)

    # save preprocessing artifacts
    artifacts = {
        "scaler_std": scaler_std,
        "pca": pca,
        "scaler_mm": scaler_mm
    }
    joblib.dump(artifacts, UCI_PROC_DIR / "artifacts.joblib")

    # save meta
    meta = {
        "seed": cfg.seed,
        "pca_dim": cfg.pca_dim,
        "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        "train_size": int(len(X_train_q)),
        "val_size": int(len(X_val_q)),
        "test_size": int(len(X_test_q))
    }
    with open(UCI_PROC_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[UCI] Done.")
    print(f"[UCI] Saved to: {UCI_PROC_DIR}")
    print(f"[UCI] PCA EVR sum: {meta['explained_variance_ratio_sum']:.4f}")

def main():
    parser = argparse.ArgumentParser(description="Preprocess UCI breast cancer data into PCA8 features for QSVM.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Overall test ratio.")
    parser.add_argument("--val_size", type=float, default=0.2, help="Overall validation ratio.")
    parser.add_argument("--pca_dim", type=int, default=8, help="Target PCA dimension.")
    args = parser.parse_args()

    cfg = UCIConfig(
        seed=args.seed,
        test_size=args.test_size,
        val_size=args.val_size,
        pca_dim=args.pca_dim,
    )
    preprocess_uci(cfg)

if __name__ == "__main__":
    main()
