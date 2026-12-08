# BabyView transcriptions

Speech pipeline for the BabyView head-camera recordings: word-level transcripts with timestamps, the voice type of
each word (adult female / adult male / key child / other child), a diarised speaker id, and spaCy annotations.
This is the pipeline used for the 2026.1 and 2026.2 releases. The original Whisper-only pipeline (2024–2025) is kept
in `whisper_pipeline/` for reference.

| step | what | tool | output (under `--out`) |
|---|---|---|---|
| `extract` | video → mp3 (44.1 kHz stereo) | ffmpeg | `<mp3-root>/<subject>/<video>.mp3` |
| `transcribe` | transcript + word alignment | WhisperX 3.7.4, `large-v3`, English | `whisperx_outputs/<subject>/<video>.json` |
| `classify` | voice type per segment (FEM, MAL, KCHI, OCH) | [VTC 2.0](https://github.com/LAAC-LSCP/VTC) | `vtc_outputs/<subject>/rttm.csv` |
| `diarise` | speaker id per word; word ↔ VTC label; merge | pyannote `speaker-diarization-3.1` | `whisperx_outputs_diarised/`, `whisperx_aligned/`, `whisperx_merged/<subject>/<video>_merged.csv` |
| `combine` | all recordings in one table | pandas | `merged_transcripts.csv` |
| `parse` | lemma, POS, dependency, … | spaCy `en_core_web_sm` 3.8.0 | `merged_transcripts_parsed.csv` |

`merged_transcripts.csv` has one row per word: `video_id, token_id, utterance_id, utterance, token_num, token,
token_start_time, token_end_time, speaker` (VTC voice type, or `unknown`), `score` (WhisperX alignment confidence)
and `speaker_id` (pyannote cluster within the recording).

## Setup

Requirements: Linux x86_64 with an NVIDIA GPU (CUDA 12.8 driver or newer), glibc ≥ 2.28, `git`, `ffmpeg`, and
[uv](https://docs.astral.sh/uv/getting-started/installation/). Python is installed by uv.

1. Get a Hugging Face token and accept the terms of
   [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and
   [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
2. Clone and set up:

   ```bash
   git clone --recurse-submodules --branch bv2026.2 https://github.com/babyview-project/transcriptions.git
   cd transcriptions
   export HF_TOKEN=hf_...        # or: uv run hf auth login
   ./setup.sh
   ```

`setup.sh` builds two environments from lock files (WhisperX needs Python 3.11; VTC needs 3.13), applies two small
patches to the pinned VTC and segma checkouts (`patches/`), and downloads all models into the usual Hugging Face /
torch caches (`HF_HOME`, `TORCH_HOME`) plus `models/VTC-2`. After that, runs need no internet: set
`HF_HUB_OFFLINE=1` on machines without it.

The environments and models take about 15 GB plus 9 GB. To put them elsewhere, set `BVTX_VTC_ENV`, `BVTX_VTC_MODEL`,
`HF_HOME`, `TORCH_HOME` and uv's `UV_PROJECT_ENVIRONMENT` before running `setup.sh` and the pipeline.

**Older Linux (e.g. CentOS 7 / Sherlock).** torch 2.8 needs glibc ≥ 2.28. Run `setup.sh` and `bvtx` inside any
container with a newer userland, e.g. `apptainer exec --nv -B /path/to/data pytorch-2.7.0-cu126.sif ./setup.sh`; the
container only provides the OS libraries, and the environments still come from the lock files.

## Running

```bash
uv run bvtx --mp3-root /path/to/mp3 --out /path/to/output                         # all steps after extract
uv run bvtx --mp3-root /path/to/mp3 --out /path/to/output --subject S00220001     # one or more subjects
uv run bvtx --mp3-root /path/to/mp3 --out /path/to/output --steps extract,transcribe,classify,diarise \
            --video-list videos.tsv                                                # from videos (TSV: subject_id, video_id, path)
uv run bvtx --help
```

Audio is expected as `<mp3-root>/<subject_id>/<video_id>.mp3`. Every step skips outputs that already exist, so a run
can be stopped and restarted, and new recordings can be added to an existing output directory. The GPU used is the
first visible one (`CUDA_VISIBLE_DEVICES`). Each step can also be run on its own, e.g.
`uv run python -m bvtx.align --out ...`.

Throughput: one A100 or L40S processes roughly 15–35 hours of audio per hour of wall time across all steps.

### On a Slurm cluster

Split the work into shards of whole subjects (each a few hours of audio) and run one job per shard; see
`examples/slurm_array.sbatch`. Afterwards, combine and parse all shards at once:

```bash
uv run python -m bvtx.combine --out /path/to/final --inputs /path/to/shards/*/whisperx_merged
uv run python -m bvtx.parse --out /path/to/final
```

## Pinned versions and patches

* Main environment: exact versions of the environment that produced 2026.1 (`pyproject.toml` constraints, `uv.lock`).
* VTC: upstream commit `b6f93ba` (`third_party/VTC`, its own `uv.lock`); weights `coml/VTC-2` at revision `91e67b5`.
  `patches/vtc-infer.patch` skips audio shorter than 10 ms and tolerates recordings with no detected speech.
* segma (VTC's backend): commit `651e9ae` (`third_party/segma`). `patches/segma-tail-chunk.patch` backports the
  upstream fix for a crash when a recording's final chunk is shorter than one receptive field (25 ms).

## Changes from the 2026.1 pipeline

* **Word ↔ VTC label (`align`).** A word now takes the label of the VTC segment it overlaps longest. The earlier
  code computed every overlap as 0, so when a word overlapped two or more VTC segments (around turn boundaries) the
  label was effectively arbitrary among them. Words inside a single segment, or in none, are unaffected. `align` and
  `merge` take seconds per recording, so earlier outputs can be relabelled from `whisperx_outputs/` and
  `vtc_outputs/` alone.
* All paths are command-line arguments; no conda, setup through uv lock files.

## Older pipeline

`whisper_pipeline/` holds the 2024–2025 Whisper pipeline and `alignment.R` the earlier transcript ↔ VTC merge, which
used the [original VTC](https://github.com/MarvinLvn/voice-type-classifier) (Lavechin et al., 2020).
