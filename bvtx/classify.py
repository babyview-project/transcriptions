"""VTC 2.0 voice-type classification (FEM/MAL/KCHI/OCH): <mp3-root>/<subj>/*.mp3 -> <out>/vtc_outputs/<subj>/rttm.csv.

Incremental: recordings already in a subject's rttm.csv are skipped and new rows are appended.
Runs VTC's own inference script in its separate environment (see setup.sh).
"""
import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

from bvtx.common import VTC_DIR, VTC_MODEL, VTC_PYTHON, layout, subjects

KEY = ("uid", "start_time_s", "duration_s", "label")


def read_rows(path: Path):
    if not path.is_file():
        return [], None
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r), r.fieldnames


def merge_rttm(dst: Path, src: Path) -> int:
    old, fields = read_rows(dst)
    new, new_fields = read_rows(src)
    seen = {tuple(r.get(k, "") for k in KEY) for r in old}
    added = [r for r in new if tuple(r.get(k, "") for k in KEY) not in seen]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or new_fields or list(KEY), extrasaction="ignore")
        w.writeheader()
        w.writerows(old + added)
    return len(added)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mp3-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subject", default="")
    p.add_argument("--work-dir", default=None, help="scratch for 16 kHz wavs (default: system temp dir)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=128)
    a = p.parse_args(argv)
    L = layout(a.out)
    for need in (VTC_PYTHON, VTC_DIR / "scripts" / "infer.py", VTC_MODEL / "model" / "best.ckpt"):
        if not need.exists():
            raise SystemExit(f"missing {need}; run ./setup.sh (or set BVTX_VTC_ENV / BVTX_VTC_DIR / BVTX_VTC_MODEL)")

    for sid in subjects(a.mp3_root, a.subject):
        mp3s = sorted(Path(a.mp3_root, sid).glob("*.mp3"))
        rttm = L.vtc / sid / "rttm.csv"
        done = {r["uid"] for r in read_rows(rttm)[0]}
        todo = [m for m in mp3s if m.stem not in done]
        print(f"{sid}: {len(mp3s)} mp3s, {len(todo)} to classify")
        if not todo:
            continue
        with tempfile.TemporaryDirectory(dir=a.work_dir, prefix=f"vtc_{sid}_") as tmp:
            wavs, chunk = Path(tmp, "wav"), Path(tmp, "out")
            wavs.mkdir()
            for m in todo:
                subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(m), "-ar", "16000", "-ac", "1",
                                str(wavs / f"{m.stem}.wav")], check=True)
            subprocess.run([str(VTC_PYTHON), "scripts/infer.py", "--wavs", str(wavs), "--output", str(chunk),
                            "--config", str(VTC_MODEL / "model" / "config.yml"),
                            "--checkpoint", str(VTC_MODEL / "model" / "best.ckpt"),
                            "--device", a.device, "--batch_size", str(a.batch_size)], cwd=VTC_DIR, check=True)
            if not (chunk / "rttm.csv").is_file():
                raise SystemExit(f"{sid}: VTC wrote no rttm.csv")
            print(f"  merged {merge_rttm(rttm, chunk / 'rttm.csv')} new rows into {rttm}")
            if (chunk / "rttm").is_dir():
                shutil.copytree(chunk / "rttm", rttm.parent / "rttm", dirs_exist_ok=True)
            raw, raw_new = rttm.parent / "raw_rttm.csv", chunk / "raw_rttm.csv"
            if raw_new.is_file():
                lines = raw_new.read_text().splitlines(keepends=True)
                with raw.open("a") as f:
                    f.writelines(lines[1:] if raw.exists() and raw.stat().st_size else lines)


if __name__ == "__main__":
    main()
