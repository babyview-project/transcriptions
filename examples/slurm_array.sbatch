#!/bin/bash
# One shard of subjects per array task. Edit the #SBATCH lines for your cluster and submit with:
#   MP3_ROOT=/path/to/mp3 OUT=/path/to/shards SHARDS=shards.tsv sbatch --array=0-N%20 examples/slurm_array.sbatch
# shards.tsv: header line, then "shard<TAB>subject_id" rows; put each subject in exactly one shard.
# Optional: CONTAINER=/path/image.sif to run inside Apptainer (hosts with glibc < 2.28); uv and ffmpeg must be on
# PATH inside it (bind their directories with BIND=dir1,dir2 and pass APPTAINERENV_PATH if needed).
#SBATCH -J bvtx
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --requeue
set -euo pipefail
: "${MP3_ROOT:?}" "${OUT:?}" "${SHARDS:?}"
REPO=${REPO:-$SLURM_SUBMIT_DIR}
SUBJ=$(awk -F'\t' -v s="$SLURM_ARRAY_TASK_ID" 'NR > 1 && $1 == s {print $2}' "$SHARDS" | sort -u | paste -sd,)
[ -n "$SUBJ" ] || { echo "no subjects for shard $SLURM_ARRAY_TASK_ID"; exit 1; }
SHARD_OUT=$OUT/$(printf "s%04d" "$SLURM_ARRAY_TASK_ID")
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
WORK=${L_SCRATCH_JOB:-${TMPDIR:-/tmp}}   # node-local scratch for temporary wavs

run() { if [ -n "${CONTAINER:-}" ]; then apptainer exec --nv -B "$REPO,$MP3_ROOT,$OUT,$WORK${BIND:+,$BIND}" "$CONTAINER" "$@"; else "$@"; fi; }

echo "shard $SLURM_ARRAY_TASK_ID: $SUBJ on $(hostname) $(date)"
cd "$REPO"
run uv run --frozen bvtx --mp3-root "$MP3_ROOT" --out "$SHARD_OUT" --subject "$SUBJ" \
    --steps transcribe,classify,diarise --work-dir "$WORK"
echo "done $(date)"
