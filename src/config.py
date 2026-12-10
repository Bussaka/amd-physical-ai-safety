from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_GEN = ROOT_DIR / "data" / "generated"
MODELS_DIR = ROOT_DIR / "models"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

SEED = 42

TARGET_COLS = [
    "risk_forward_1s", "risk_forward_2s", "risk_forward_3s",
    "risk_slow_1s", "risk_slow_2s", "risk_slow_3s",
    "risk_stop_1s", "risk_stop_2s", "risk_stop_3s",

]
