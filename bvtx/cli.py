"""BabyView speech pipeline, end to end.

  extract     videos -> mp3                              (only with --video-root / --video-list)
  transcribe  WhisperX large-v3 + word alignment          -> whisperx_outputs/
  classify    VTC 2.0 voice type (FEM/MAL/KCHI/OCH)        -> vtc_outputs/
  diarise     pyannote speaker ids, then align words to VTC labels and merge
                                                          -> whisperx_outputs_diarised/, whisperx_aligned/, whisperx_merged/
  combine     one table of all words                      -> merged_transcripts.csv
  parse       spaCy en_core_web_sm annotation             -> merged_transcripts_parsed.csv

Every step skips work that is already on disk, so an interrupted run can simply be restarted.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from bvtx.common import layout, nvidia_lib_path, subjects

STEPS = ["extract", "transcribe", "classify", "diarise", "combine", "parse"]


def run(module, *args, env=None):
    print(f"\n=== {module} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-m", f"bvtx.{module}", *args], env=env, check=True)


def status(mp3_root, out, subject):
    L = layout(out)
    print(f"\n{'subject':<12}{'mp3':>7}{'transcribed':>13}{'diarised':>10}{'merged':>8}")
    for sid in subjects(mp3_root, subject):
        n = [len(list(d.glob(g))) for d, g in [(Path(mp3_root, sid), "*.mp3"), (L.transcripts / sid, "*.json"),
                                               (L.diarised / sid, "*.json"), (L.merged / sid, "*.csv")]]
        print(f"{sid:<12}{n[0]:>7}{n[1]:>13}{n[2]:>10}{n[3]:>8}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="bvtx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mp3-root", required=True, help="audio as <mp3-root>/<subject_id>/<video_id>.mp3")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--steps", default="transcribe,classify,diarise,combine,parse",
                   help=f"comma-separated subset of {','.join(STEPS)} (default: all but extract)")
    p.add_argument("--subject", default="", help="comma-separated subject ids (default: all under --mp3-root)")
    p.add_argument("--video-root", help="extract: find *.mp4 recursively here")
    p.add_argument("--video-list", help="extract: TSV with subject_id, video_id, path")
    p.add_argument("--work-dir", help="classify: scratch space for temporary wavs (default: system temp)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16, help="transcribe: WhisperX batch size")
    p.add_argument("--workers", type=int, default=4, help="extract: parallel ffmpeg processes")
    a = p.parse_args(argv)

    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    if bad := set(steps) - set(STEPS):
        p.error(f"unknown step(s) {sorted(bad)}; choose from {STEPS}")
    common = ["--out", a.out] + (["--subject", a.subject] if a.subject else [])
    mp3 = ["--mp3-root", a.mp3_root]
    env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, [nvidia_lib_path(), env.get("LD_LIBRARY_PATH", "")]))

    for step in STEPS:
        if step not in steps:
            continue
        if step == "extract":
            if not (a.video_root or a.video_list):
                p.error("extract needs --video-root or --video-list")
            src = ["--video-root", a.video_root] if a.video_root else ["--video-list", a.video_list]
            run("extract", *src, *mp3, "--workers", str(a.workers), *(["--subject", a.subject] if a.subject else []))
        elif step == "transcribe":
            run("transcribe", *mp3, *common, "--device", a.device, "--batch-size", str(a.batch_size), env=env)
        elif step == "classify":
            run("classify", *mp3, *common, "--device", a.device, *(["--work-dir", a.work_dir] if a.work_dir else []),
                env=env)
        elif step == "diarise":
            run("diarise", *mp3, *common, "--device", a.device, env=env)
            run("align", *common)
            run("merge", *common)
        elif step == "combine":
            run("combine", "--out", a.out)
        elif step == "parse":
            run("parse", "--out", a.out)
    status(a.mp3_root, a.out, a.subject)


if __name__ == "__main__":
    main()
