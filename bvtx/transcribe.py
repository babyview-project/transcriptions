"""WhisperX transcription with word-level alignment: <mp3-root>/<subj>/<vid>.mp3 -> <out>/whisperx_outputs/<subj>/<vid>.json."""
import argparse
import json
import os

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # torch>=2.6 weights_only breaks pyannote VAD checkpoints

import whisperx
from tqdm import tqdm

from bvtx.common import atomic_write, layout, subjects


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mp3-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subject", default="")
    p.add_argument("--model", default="large-v3")
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--language", default="en")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    L = layout(a.out)

    model = whisperx.load_model(a.model, a.device, compute_type=a.compute_type, language=a.language)
    align_model, align_meta = whisperx.load_align_model(language_code=a.language, device=a.device)

    for sid in subjects(a.mp3_root, a.subject):
        src = os.path.join(a.mp3_root, sid)
        if not os.path.isdir(src):
            print(f"{sid}: no mp3 dir at {src}; skipping")
            continue
        mp3s = sorted(f for f in os.listdir(src) if f.endswith(".mp3"))
        print(f"{sid}: {len(mp3s)} mp3 files")
        for f in tqdm(mp3s, desc=sid):
            out = L.transcripts / sid / f.replace(".mp3", ".json")
            if out.exists():
                continue
            audio = whisperx.load_audio(os.path.join(src, f))
            result = model.transcribe(audio, batch_size=a.batch_size)
            result = whisperx.align(result["segments"], align_model, align_meta, audio, a.device,
                                    return_char_alignments=False)
            result["language"] = result.get("language", "unknown")
            atomic_write(out, lambda t: json.dump(result, open(t, "w")))


if __name__ == "__main__":
    main()
