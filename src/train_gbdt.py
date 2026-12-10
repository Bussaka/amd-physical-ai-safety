import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import joblib
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

from src.config import DATA_RAW, MODELS_DIR, SUBMISSIONS_DIR, SEED, TARGET_COLS
from src.metrics import competition_score, enforce_monotonicity
from src.physics_features import extract_episode_features


def extract_matrix(df: pd.DataFrame, base_dir: Path, cache_path: Path| None = None) -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        print(f"Loading cached features from {cache_path} ")
        return np.load(cache_path)

    paths = [str(base_dir / rel) for rel in df["sequence_path"]]
    missing = [p for p in paths[:5] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing NPZ files (e.g., {missing[0]}). "
            "Ensure generated training NPZs or extracted TestInputs/ exist beside the CSV."
        )
    print(f"Extracting physics features for {len(paths)} episodes...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        feats = list(ex.map(extract_episode_features, paths, chunksize=32))


    X = np.stack(feats).astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, X)
        print(f"Saved feature cache to {cache_path} with shape {X.shape}")
    return X


def build_estimator(model_type: str, seed: int):
    if model_type == "et":
        return ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=3,
            max_features=0.75,
            n_jobs=-1,
            random_state=seed,
        )
    elif model_type == "hgb":
        return MultiOutputRegressor(
            HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.03,
                max_iter=350,
                max_leaf_nodes=31,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=seed,
            ),
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def run_cv_and_predict(
    train_csv: Path,
    folds_csv: Path,
    test_csv: Path | None,
    model_type: str = "et",
    tag: str = "gbdt_v1",
):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_csv)
    folds_df = pd.read_csv(folds_csv)[["ID", "fold"]]
    train_df = train_df.merge(folds_df, on="ID", how="inner")

    X = extract_matrix(train_df, train_csv.parent, MODELS_DIR / f"X_train_{tag}.npy")
    y = train_df[TARGET_COLS].to_numpy(dtype=np.float32)
    folds = train_df["fold"].to_numpy()

    oof_preds = np.zeros_like(y)
    fold_models = []

    for fold in sorted(np.unique(folds)):
        tr_idx = folds != fold
        va_idx = folds == fold
        model = build_estimator(model_type, SEED + int(fold))
        model.fit(X[tr_idx], y[tr_idx])
        oof_preds[va_idx] = model.predict(X[va_idx])
        fold_models.append(model)

    raw_score, _ = competition_score(y, oof_preds)
    mono_oof = enforce_monotonicity(oof_preds)
    mono_score, col_rmses = competition_score(y, mono_oof)

    print(f"\n=== 9-FOLD CV RESULTS ({model_type.upper()}) ===")
    print(f"Raw OOF Score       : {raw_score:.6f}")
    print(f"Monotonic OOF Score : {mono_score:.6f}")
    for col, r in zip(TARGET_COLS, col_rmses):
        print(f"  {col:18s}: RMSE = {r:.5f}")

    np.save(MODELS_DIR / f"oof_{tag}_{model_type}.npy", mono_oof)
    joblib.dump(fold_models, MODELS_DIR / f"models_{tag}_{model_type}.joblib")

    if test_csv is not None:
        test_df = pd.read_csv(test_csv)
        X_test = extract_matrix(test_df, test_csv.parent, MODELS_DIR / f"X_test_{tag}.npy")
        test_preds = np.mean([m.predict(X_test) for m in fold_models], axis=0)
        test_preds = enforce_monotonicity(test_preds)

        assert np.isfinite(test_preds).all(), "Non-finite test predictions detected!"
        assert ((test_preds >= 0.0) & (test_preds <= 1.0)).all(), "Predictions out of [0, 1]!"

        sub = pd.DataFrame(test_preds, columns=TARGET_COLS)
        sub.insert(0, "ID", test_df["ID"].to_numpy())
        sub_path = SUBMISSIONS_DIR / f"sub_{tag}_{model_type}_cv{mono_score:.5f}.csv"
        sub.to_csv(sub_path, index=False)
        print(f"\nSaved verified submission ({len(sub)} rows) to {sub_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=Path, required=True, help="Path to generated/Train.csv")
    parser.add_argument("--folds_csv", type=Path, default=DATA_RAW / "train_folds.csv")
    parser.add_argument("--test_csv", type=Path, default=None, help="Path to data/raw/Test.csv")
    parser.add_argument("--model_type", choices=["et", "hgb"], default="et")
    parser.add_argument("--tag", type=str, default="phys_v1")
    args = parser.parse_args()

    run_cv_and_predict(args.train_csv, args.folds_csv, args.test_csv, args.model_type, args.tag)
