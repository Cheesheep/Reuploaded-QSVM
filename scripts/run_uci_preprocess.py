from src.preprocessing.uci_preprocess import UCIConfig, preprocess_uci

if __name__ == "__main__":
    cfg = UCIConfig(seed=42, pca_dim=8, test_size=0.2, val_size=0.2)
    preprocess_uci(cfg)