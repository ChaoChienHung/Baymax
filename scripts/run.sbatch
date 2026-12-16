#!/usr/bin/env bash
#SBATCH --job-name=baymax-baseline
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100-80:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Baymax repository root}"
root="$PWD"
run="${RUN_NAME:?Set a unique RUN_NAME}"
[[ "$run" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo 'Invalid RUN_NAME' >&2; exit 2; }
upstream="${UPSTREAM_DIR:-$root/third_party/open_solved_jepa}"
python_bin="${PYTHON_BIN:-$root/.venv/bin/python}"
[[ -x "$python_bin" && -f "$upstream/src/train.py" ]] || { echo 'Python environment or upstream checkout missing' >&2; exit 2; }
[[ -z "$(git -C "$upstream" status --porcelain)" ]] || { echo 'Upstream checkout has uncommitted changes; commit or clean them first' >&2; exit 2; }
run_dir="$root/runs/$run"
mkdir -p "$root/runs"
mkdir "$run_dir" || { echo 'Run already exists; choose another RUN_NAME' >&2; exit 2; }
modes="${MODES:-platonic_intact}"
steps="${STEPS:-2}"
batch="${BATCH_SIZE:-4}"
seed="${SEED:-3072}"
{
  printf 'baymax_commit=%s\n' "$(git -C "$root" rev-parse HEAD)"
  printf 'baymax_dirty=%s\n' "$(test -z "$(git -C "$root" status --porcelain)" && echo false || echo true)"
  printf 'upstream_commit=%s\n' "$(git -C "$upstream" rev-parse HEAD)"
  printf 'job_id=%s\nmodes=%s\nsteps=%s\nbatch_size=%s\nseed=%s\n' "${SLURM_JOB_ID:-local}" "$modes" "$steps" "$batch" "$seed"
  "$python_bin" --version
  "$python_bin" -m pip freeze
} > "$run_dir/settings.txt"
cd "$upstream"
srun "$python_bin" src/train.py --modes "$modes" --steps "$steps" --batch-size "$batch" --seed "$seed" --out-dir "$run_dir" 2>&1 | tee "$run_dir/train.log"
