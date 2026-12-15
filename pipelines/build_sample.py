import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SAMPLE_PATH, iter_raw


def main(frac: float, seed: int, chunksize: int) -> None:
    parts, total = [], 0
    reader = iter_raw(chunksize=chunksize)
    for i, chunk in enumerate(reader):
        total += len(chunk)
        parts.append(chunk.sample(frac=frac, random_state=seed + i))
        print(f"chunk {i}: read {total:,} rows", flush=True)

    sample = pd.concat(parts, ignore_index=True)
    sample["Complaint ID"] = sample["Complaint ID"].astype("int64")
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(SAMPLE_PATH, index=False)
    print(f"Saved {len(sample):,} of {total:,} rows to {SAMPLE_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunksize", type=int, default=1_000_000)
    a = p.parse_args()
    main(a.frac, a.seed, a.chunksize)
