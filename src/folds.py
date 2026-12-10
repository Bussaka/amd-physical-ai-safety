import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from src.config import DATA_RAW, SEED


def create_folds(n_splits: int = 9) -> pd.DataFrame:
    train = pd.read_csv(DATA_RAW / "Train.csv")
    meta = pd.read_csv(DATA_RAW / "TrainMetadata.csv")
    df = train.merge(meta, on="ID", how="left")

    # 3 scenes x 3 avatars = 9 balanced (scene, avatar) groups of 96 episodes each
    df["scene_avatar"] = df["scene"].astype(str) + "_" + df["avatar"].astype(str)

    # Stratify by encounter family (12 classes, smallest has 36 samples -> 4 per fold)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df["family"], groups=df["scene_avatar"])):
        df.loc[val_idx, "fold"] = fold

    print("=== 9-FOLD (SCENE x AVATAR) DISTRIBUTION ===")
    summary = df.groupby("fold").agg(
        count=("ID", "count"),
        scene_avatar=("scene_avatar", "first"),
        fwd_3s=("risk_forward_3s", "mean"),
        slow_3s=("risk_slow_3s", "mean"),
        stop_3s=("risk_stop_3s", "mean"),
    )
    print(summary)

    out_path = DATA_RAW / "train_folds.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved 9-fold split to {out_path}")
    return df


if __name__ == "__main__":
    create_folds()
