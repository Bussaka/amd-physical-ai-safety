import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from src.config import ROOT_DIR, DATA_RAW

def inspect_generator_dir():
    gen_dir = ROOT_DIR / "data" / "generator"
    print("=== GENERATOR DIRECTORY TREE ===")
    files = sorted([p for p in gen_dir.rglob("*") if p.is_file()])
    for f in files:
        print(f"  {f.relative_to(gen_dir)} ({f.stat().st_size / 1024:.1f} KB)")

    # Print TRAIN_GENERATION.json or simulator README if present
    for jf in gen_dir.rglob("*.json"):
        print(f"\n=== {jf.name} (preview) ===")
        text = jf.read_text(encoding="utf-8", errors="ignore")
        print(text[:1200])

    for md in gen_dir.rglob("README.md"):
        print(f"\n=== {md.relative_to(gen_dir)} ===")
        print(md.read_text(encoding="utf-8", errors="ignore")[:2000])

def inspect_sample_npz():
    test_csv = pd.read_csv(DATA_RAW / "Test.csv")
    sample_rel = test_csv.loc[0, "sequence_path"]
    sample_path = DATA_RAW / sample_rel

    print("\n=== SAMPLE TEST NPZ CHECK ===")
    print(f"Expected path: {sample_path}")
    if not sample_path.exists():
        print("Status: TestInputs not extracted at expected path yet. checking any .npz under data/raw/...")
        found = list(DATA_RAW.rglob("*.npz"))
        if not found:
            print("No .npz files found yet-finish extracting Testinputs.zip into data/raw/ first.")
            return
        sample_path = found[0]
        print(f"Inspecting found .npz: {sample_path}")

    with np.load(sample_path, allow_pickle=False) as z:
        print(f"keys ({len(z.files)}): {z.files}")
        for k in z.files:
            arr = z[k]
            stats = ""
            if np.issubdtype(arr.dtype, np.number) and arr.size > 0:
                stats = f"| min={arr.min():.4f}, max={arr.max():.4f}, mean={arr.mean():.4f}"
            print(f"  {k:22s}: shape={str(arr.shape):18s} dtype={str(arr.dtype):10s} {stats}")

        if "telemetry" in z.files:
            print("\nTelemetry rows (frames 0..8):")
            print(np.round(z["telemetry"], 4))
        if "angular_velocity" in z.files:
            print("\nAngular velocity (frames 0..8):")
            print(np.round(z["angular_velocity"], 4))

if __name__ == "__main__":
    inspect_generator_dir()
    inspect_sample_npz()