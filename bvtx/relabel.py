"""Update the `speaker` column of an existing parsed transcript table from re-aligned merged files.

Used to carry the fixed word <-> VTC overlap rule into tables built by older versions of the pipeline without
re-running spaCy: run `align` and `merge` into a fresh --out (with whisperx_outputs/, vtc_outputs/ and
whisperx_outputs_diarised/ pointing at the original intermediates), then

    python -m bvtx.relabel --out NEW --parsed OLD/merged_transcripts_parsed.csv --output NEW/merged_transcripts_parsed.csv

Rows are matched on (video_id, token_id); every other column is copied through as text, unchanged.
Fails if any row of the old table has no counterpart in the new merged files, or vice versa.
"""
import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from bvtx.common import layout

KEY = ["video_id", "token_id"]


def load_new(merged_dirs) -> pd.Series:
    files = sorted(f for d in merged_dirs for f in Path(d).rglob("*_merged.csv"))
    parts = [pd.read_csv(f, usecols=KEY + ["speaker"], dtype=str, keep_default_na=False)
             for f in tqdm(files, desc="reading merged")]
    new = pd.concat(parts, ignore_index=True)
    if new.duplicated(KEY).any():
        raise SystemExit("duplicate (video_id, token_id) in merged files")
    return new.set_index(KEY).speaker


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="dir whose whisperx_merged/ holds the re-aligned files")
    p.add_argument("--merged", nargs="*", help="whisperx_merged dirs to use instead (e.g. a release plus a gap run)")
    p.add_argument("--parsed", required=True, help="existing merged_transcripts_parsed.csv")
    p.add_argument("--output", required=True)
    p.add_argument("--chunk-size", type=int, default=2_000_000)
    p.add_argument("--subset", action="store_true",
                   help="the table covers only some of the merged videos (e.g. an older release); check those only")
    a = p.parse_args(argv)
    new = load_new(a.merged or [layout(a.out).merged])
    if a.subset:
        vids = set(pd.read_csv(a.parsed, usecols=["video_id"], dtype=str).video_id)
        new = new[new.index.get_level_values("video_id").isin(vids)]
    seen, changes, rows, changed = set(), Counter(), 0, 0
    out = Path(a.output)
    tmp = out.with_name(out.name + ".tmp")
    for i, chunk in enumerate(tqdm(pd.read_csv(a.parsed, dtype=str, keep_default_na=False, chunksize=a.chunk_size),
                                   desc="relabelling")):
        idx = pd.MultiIndex.from_frame(chunk[KEY])
        lab = new.reindex(idx)
        if lab.isna().any():
            miss = chunk[lab.isna().to_numpy()][KEY].head(3).to_dict("records")
            raise SystemExit(f"{int(lab.isna().sum())} rows of {a.parsed} not in merged files, e.g. {miss}")
        lab = lab.to_numpy()
        diff = chunk.speaker.to_numpy() != lab
        changes.update(zip(chunk.speaker[diff], lab[diff]))
        changed += int(diff.sum())
        rows += len(chunk)
        seen.update(map(tuple, chunk[KEY].drop_duplicates().to_numpy()))
        chunk["speaker"] = lab
        chunk.to_csv(tmp, mode="w" if i == 0 else "a", header=i == 0, index=False)
    if len(seen) != len(new):
        raise SystemExit(f"{len(new) - len(seen)} merged tokens are missing from {a.parsed}")
    tmp.replace(out)
    print(f"{rows:,} rows, {len(seen):,} tokens; speaker changed on {changed:,} rows ({changed / rows:.2%})")
    for (o, n), c in changes.most_common(12):
        print(f"  {o:>8} -> {n:<8} {c:,}")


if __name__ == "__main__":
    main()
