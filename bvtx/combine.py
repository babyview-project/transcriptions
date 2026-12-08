"""Concatenate per-recording merged CSVs into one table sorted by (video_id, token_id).

Default input is <out>/whisperx_merged; pass --inputs to combine several runs (e.g. one per cluster shard).
"""
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from bvtx.common import layout


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--inputs", nargs="*", help="whisperx_merged dirs to combine (default: <out>/whisperx_merged)")
    p.add_argument("--output", help="default: <out>/merged_transcripts.csv")
    a = p.parse_args(argv)
    L = layout(a.out)
    files = sorted(f for d in (a.inputs or [L.merged]) for f in Path(d).rglob("*_merged.csv"))
    if not files:
        raise SystemExit("no *_merged.csv files found")
    dfs = []
    for f in tqdm(files, desc="reading"):
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"error reading {f}: {e}")
            continue
        if not df.empty:
            dfs.append(df)
    out = Path(a.output or L.combined)
    merged = pd.concat(dfs, ignore_index=True).sort_values(["video_id", "token_id"]).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    print(f"wrote {len(merged):,} rows from {len(dfs)} files to {out}")


if __name__ == "__main__":
    main()
