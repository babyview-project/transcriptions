"""pyannote speaker diarisation via WhisperX; assigns a speaker id to each transcribed word.

<out>/whisperx_outputs/<subj>/<vid>.json + mp3 -> <out>/whisperx_outputs_diarised/<subj>/<vid>_diarised.json.
Needs a Hugging Face token with access to pyannote/speaker-diarization-3.1 (HF_TOKEN or `hf auth login`),
unless the model is already cached and HF_HUB_OFFLINE=1.
"""
import argparse
import json
import os

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import whisperx
from tqdm import tqdm
from whisperx.diarize import DiarizationPipeline

from bvtx.common import atomic_write, hf_token, layout, subjects


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mp3-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subject", default="")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    L = layout(a.out)

    pipeline = DiarizationPipeline(use_auth_token=hf_token(), device=a.device)
    for sid in subjects(L.transcripts, a.subject):
        ts = L.transcripts / sid
        if not ts.is_dir():
            print(f"{sid}: no transcripts at {ts}; skipping")
            continue
        jsons = sorted(ts.glob("*.json"))
        print(f"{sid}: {len(jsons)} transcript json files")
        for j in tqdm(jsons, desc=sid):
            out = L.diarised / sid / f"{j.stem}_diarised.json"
            if out.exists():
                continue
            mp3 = os.path.join(a.mp3_root, sid, f"{j.stem}.mp3")
            if not os.path.exists(mp3):
                print(f"missing audio {mp3}; skipping")
                continue
            segments = pipeline(whisperx.load_audio(mp3))
            result = whisperx.assign_word_speakers(segments, json.load(open(j)))
            atomic_write(out, lambda t: json.dump(result, open(t, "w")))


if __name__ == "__main__":
    main()
