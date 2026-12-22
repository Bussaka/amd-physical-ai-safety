import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from src.config import DATA_RAW
from src.physics_features import extract_episode_features

def verify_test_packets():
    test_csv = pd.read_csv(DATA_RAW / "Test.csv")
    paths = [DATA_RAW / rel for rel in test_csv["sequence_path"]]
    missing = [p for p in paths if not p.exists()]

    print(f"Total Test.csv rows : {len(test_csv)}")
    print(f"Missing .npz files : {len(missing)}")
    if missing:
        print(f"First missing path : {missing[0]}")
        print("check whether extraction created a nested TestInputs/TestInputs/ folder.")
        return

    # Inspect the very first real test packet
    sample_path =paths[0]
    with np.load(sample_path, allow_pickle=False) as z:
        print(f"\n=== REAL TEST PACKET ({sample_path.name}) ===")
        for k in z.files:
            arr = z[k]
            print(f"  {k:20s}: shape={str(arr.shape):16s} dtype={str(arr.dtype):8s} min={arr.min():.3f} max={arr.max():.3f}")

    # Benchmark physics feature extraction on 50 real test episodes
    t0 = time.perf_counter()
    sample_feats = np.stack([extract_episode_features(str(p)) for p in paths[:50]])
    dt = time.perf_counter() - t0

    print(f"\n=== REAL FEATURE EXTRACTION BENCHMARK (50 episodes) ===")
    print(f"Matrix shape : {sample_feats.shape} | Finite: {np.isfinite(sample_feats).all()}")
    print(f"Time for 50  : {dt:.2f}s (~{dt / 50 * 2160 / 4:.1f}s estimated for all 2,160 with 4 workers)")

if __name__ == "__main__":
    verify_test_packets()