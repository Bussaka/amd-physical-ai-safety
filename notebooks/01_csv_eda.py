import numpy as np
import pandas as pd
from src.config import DATA_RAW
from src.metrics import competition_score, enforce_monotonicity

# 1. Load the csv files
train = pd.read_csv(DATA_RAW / "Train.csv")
meta = pd.read_csv(DATA_RAW / "TrainMetadata.csv")
test = pd.read_csv(DATA_RAW / "Test.csv")
sub = pd.read_csv(DATA_RAW / "SampleSubmission.csv")

# 2. check the shape and column alignment
target_cols = list (sub.columns[1:])
print("===SHAPES===")
print(f"Train: {train.shape} | Meta: {meta.shape} | Test: {test.shape} | SampleSub: {sub.shape}")

print("\n=== COLUMNS ===")
print("Train", list(train.columns))
print("Meta", list(meta.columns))
print("Test", list(test.columns))
print("Targets (from SampleSub):", target_cols)

# 3. Preview first rows and missing values
print("\n=== TRAIN HEAD ===")
print(train.head(3))

print("\n=== META HEAD ===")
print(meta.head(3))

print("\n=== MISSING VALUES ===")
print("Train nulls:", train.isnull().sum().sum())
print("Meta nulls:", meta.isnull().sum().sum())
print("Test nulls:", test.isnull().sum().sum())

# 4. Target distributions and monocity verification
y_true = train[target_cols].values
mono_diff = np.abs(y_true - enforce_monotonicity(y_true)).max()
print(f"\n=== TARGET STATS (Max monotonicity violation in ground truth: {mono_diff:.6f}) ===")
print(train[target_cols].describe().T[["mean", "std", "min", "50%", "max"]])

# 5. Constant-mean baseline CV benchmark
mean_preds = np.tile(y_true.mean(axis=0), (len(train), 1))
base_score, col_rmse = competition_score(y_true, mean_preds)
print(f"\n=== CONSTANT-MEAN BASELINE SCORE: {base_score:.6f} ===")
for col, r in zip(target_cols, col_rmse):
    print(f"  {col:22s} RMSE: {r:.5f}")