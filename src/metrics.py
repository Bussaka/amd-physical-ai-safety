import numpy as np

def enforce_monotonicity(preds: np.ndarray) -> np.ndarray:
    """
    Ensure cumulative risk does not decrease across 1s -> 2s -> 3s withinn each action (foward: 0..2, slow: 3..5, stop: 6..8).
    """
    clipped = np.clip(preds, 0.0, 1.0).copy()
    for start in (0, 3, 6):
        clipped[:, start : start + 3] = np.maximum.accumulate(
            clipped[:, start : start + 3], axis=1
        )
    return clipped
def competition_score(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Returns (overall_score, per_column_rmse_array).
    Leaderboard score = 1 - mean(per-column RMSE across all 9 targets).
    """

    y_pred = np.clip(y_pred, 0.0, 1.0)
    per_column_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
    score = float(1.0 - np.mean(per_column_rmse))
    return score, per_column_rmse
