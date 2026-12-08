"""Shared paths and helpers. All locations come from the CLI; nothing here is machine-specific."""
import os
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]

# VTC lives in its own environment (Python 3.13); defaults are relative to this repo, overridable by env vars.
VTC_DIR = Path(os.environ.get("BVTX_VTC_DIR", REPO / "third_party" / "VTC"))
VTC_PYTHON = Path(os.environ.get("BVTX_VTC_ENV", REPO / ".venv-vtc")) / "bin" / "python"
VTC_MODEL = Path(os.environ.get("BVTX_VTC_MODEL", REPO / "models" / "VTC-2"))
VTC_MODEL_REPO, VTC_MODEL_REV = "coml/VTC-2", "91e67b508c9532af2d44319ba5dc623369b4ffba"


def layout(out) -> SimpleNamespace:
    """Output tree under --out (directory names match the 2025/2026 releases)."""
    out = Path(out)
    return SimpleNamespace(
        out=out,
        transcripts=out / "whisperx_outputs",            # <subj>/<vid>.json
        vtc=out / "vtc_outputs",                         # <subj>/rttm.csv
        diarised=out / "whisperx_outputs_diarised",      # <subj>/<vid>_diarised.json
        aligned=out / "whisperx_aligned",                # <subj>/<vid>_aligned.csv
        merged=out / "whisperx_merged",                  # <subj>/<vid>_merged.csv
        combined=out / "merged_transcripts.csv",
        parsed=out / "merged_transcripts_parsed.csv",
    )


def subjects(root, subject: str = "") -> list[str]:
    """Subject ids to process: the comma-separated --subject, else every S* directory under root."""
    if subject:
        return [s.strip() for s in subject.split(",") if s.strip()]
    root = Path(root)
    return sorted(d.name for d in root.iterdir() if d.is_dir() and d.name.startswith("S")) if root.is_dir() else []


def nvidia_lib_path() -> str:
    """Library dirs of the pip-installed CUDA wheels; CTranslate2 resolves cuDNN through LD_LIBRARY_PATH."""
    try:
        import nvidia
    except ImportError:
        return ""
    return ":".join(str(p) for base in nvidia.__path__ for p in sorted(Path(base).glob("*/lib")))


def hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    from huggingface_hub import get_token
    return get_token()


def atomic_write(path: Path, write):
    """Write via a temp file so an interrupted run never leaves a truncated output that looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)
