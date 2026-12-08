#!/usr/bin/env bash
# One-time setup. Needs: git, uv (https://docs.astral.sh/uv/), ffmpeg on PATH, Linux x86_64, glibc >= 2.28
# (on older hosts, e.g. CentOS 7, run this and the pipeline inside a container; see README).
#
#   ./setup.sh                 # environments + models (needs a Hugging Face token for pyannote; see README)
#   ./setup.sh --no-models     # environments only
#
# Creates  .venv        WhisperX / pyannote / spaCy (Python 3.11, exact pins in uv.lock)
#          .venv-vtc    VTC 2.0 (Python 3.13, from third_party/VTC/uv.lock)   [override: BVTX_VTC_ENV]
#          models/VTC-2 VTC weights                                         [override: BVTX_VTC_MODEL]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for c in uv ffmpeg; do command -v $c >/dev/null || { echo "setup: '$c' not found on PATH" >&2; exit 1; }; done

# git is only needed to fetch the submodules (e.g. clone with --recurse-submodules on a machine that has git)
if [[ ! -f third_party/VTC/scripts/infer.py || ! -f third_party/segma/src/segma/inference.py ]]; then
  git submodule update --init third_party/VTC third_party/segma
fi
apply() {  # idempotent: skip if already applied
  if command -v git >/dev/null; then
    git -C "$1" apply --reverse --check "$PWD/$2" 2>/dev/null && return
    git -C "$1" apply "$PWD/$2"
  else
    command -v patch >/dev/null || { echo "setup: need 'git' or 'patch' on PATH to apply $2" >&2; exit 1; }
    patch -d "$1" -p1 -R -f -s --dry-run < "$2" >/dev/null 2>&1 && return
    patch -d "$1" -p1 -f -s < "$2"
  fi
}
apply third_party/VTC patches/vtc-infer.patch
apply third_party/segma patches/segma-tail-chunk.patch

echo "== main environment (.venv)"
uv sync --frozen

VTC_ENV=${BVTX_VTC_ENV:-$PWD/.venv-vtc}
echo "== VTC environment ($VTC_ENV)"
# --no-config: the VTC env must not inherit this project's settings (its version constraints are for WhisperX)
uv venv --no-config --allow-existing --python 3.13 "$VTC_ENV"
(cd third_party/VTC && uv export --frozen --no-hashes --no-emit-project --no-emit-package segma) > "$VTC_ENV/vtc-requirements.txt"
VIRTUAL_ENV=$VTC_ENV uv pip install --no-config -r "$VTC_ENV/vtc-requirements.txt"
VIRTUAL_ENV=$VTC_ENV uv pip install --no-config --no-deps --reinstall ./third_party/segma   # patched checkout of the locked commit
"$VTC_ENV/bin/python" -c "import segma, pyannote.audio, torch; print('VTC env ok, torch', torch.__version__)"

if [[ "${1:-}" != "--no-models" ]]; then
  echo "== models"
  uv run --frozen bvtx-prefetch
fi
uv run --frozen python -c "import torch, whisperx, spacy; print('main env ok, torch', torch.__version__, 'CUDA', torch.version.cuda)"
echo "setup done"
