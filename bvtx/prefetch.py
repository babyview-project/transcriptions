"""Download every model the pipeline uses into the local caches (HF_HOME / TORCH_HOME), so that later runs work
offline (HF_HUB_OFFLINE=1), e.g. on cluster compute nodes without internet access.

Needs a Hugging Face token that has accepted the pyannote/speaker-diarization-3.1 terms (HF_TOKEN or `hf auth login`).
"""
import os

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import spacy
import whisperx
from huggingface_hub import snapshot_download
from whisperx.diarize import DiarizationPipeline

from bvtx.common import VTC_MODEL, VTC_MODEL_REPO, VTC_MODEL_REV, hf_token


def main():
    snapshot_download(VTC_MODEL_REPO, revision=VTC_MODEL_REV, local_dir=VTC_MODEL)
    print(f"VTC weights -> {VTC_MODEL}")
    whisperx.load_model("large-v3", "cpu", compute_type="int8", language="en")
    whisperx.load_align_model(language_code="en", device="cpu")
    print("WhisperX large-v3 + wav2vec2 alignment model cached")
    token = hf_token()
    if not token:
        raise SystemExit("no Hugging Face token: set HF_TOKEN or run `uv run hf auth login`, accept the terms at "
                         "https://huggingface.co/pyannote/speaker-diarization-3.1, then rerun `uv run bvtx-prefetch`")
    DiarizationPipeline(use_auth_token=token, device="cpu")
    print("pyannote speaker-diarization-3.1 cached")
    spacy.load("en_core_web_sm")
    print("all models ready")


if __name__ == "__main__":
    main()
