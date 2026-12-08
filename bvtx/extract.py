"""Extract MP3 audio from videos into <mp3-root>/<subject>/<video_id>.mp3 (44.1 kHz stereo).

Videos come from --video-list (TSV with columns subject_id, video_id, path) or every *.mp4 under --video-root,
in which case subject_id is the file-name prefix before the first "_" (BabyView naming). Skips finished files.
"""
import argparse
import csv
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm


def jobs(a):
    if a.video_list:
        with open(a.video_list, newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                yield r["subject_id"], r["video_id"], r["path"]
    else:
        for v in sorted(p for p in Path(a.video_root).rglob("*") if p.suffix.lower() == ".mp4"):
            yield v.name.split("_")[0], v.stem, str(v)


def extract(video, mp3: Path, bitrate):
    if mp3.exists() and mp3.stat().st_size:
        return "skip"
    mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp3.with_name(mp3.name + ".tmp")
    r = subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-threads", "2", "-i", video, "-vn",
                        "-ar", "44100", "-ac", "2", "-b:a", bitrate, "-f", "mp3", str(tmp)], capture_output=True)
    if r.returncode:
        tmp.unlink(missing_ok=True)
        return f"FAIL {video}: {r.stderr.decode()[-300:]}"
    os.replace(tmp, mp3)
    return "ok"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video-root")
    src.add_argument("--video-list")
    p.add_argument("--mp3-root", required=True)
    p.add_argument("--subject", default="", help="comma-separated subject ids to keep")
    p.add_argument("--bitrate", default="128k")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    keep = set(filter(None, a.subject.split(",")))
    todo = [(v, Path(a.mp3_root, s, f"{vid}.mp3")) for s, vid, v in jobs(a) if not keep or s in keep]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(tqdm(ex.map(lambda t: extract(*t, a.bitrate), todo), total=len(todo), desc="extract"))
    fails = [r for r in res if r.startswith("FAIL")]
    print(f"{res.count('ok')} extracted, {res.count('skip')} already present, {len(fails)} failed")
    print("\n".join(fails))


if __name__ == "__main__":
    main()
