#!/usr/bin/env bash
# One prior-dial restart (cohort size × pseudo-count η_0 × seed), on one RTX 6000.
#
# Usage (on Vaxtron), after the matching SIF exists:
#
#   sbatch dial_job.sh <tag>
#
# Task id maps onto 4 cohort sizes × 4 pseudo-counts × 64 seeds (1024 tasks).
# Seed is the fast index, so tasks 0-63 are the 64 restarts of the first cell.
#
# Some controllers cap an array at 1001 tasks. Submit the sweep in two waves:
#
#   sbatch --array=0-511%6 dial_job.sh <tag>
#   TASK_OFFSET=512 sbatch --array=0-511%6 dial_job.sh <tag>
#
# Dataset (not in git), bind-mounted at `/data`:
#   ${PROJECT_ROOT}/jobs/input/train.parquet
#
# Export PROJECT_ROOT before sbatch. Point --output and --error at
# ${PROJECT_ROOT}/logs/. This script is not submitted by CI.
#
#SBATCH --job-name=mbn-dial
#SBATCH --partition=gpu_xe7745
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --qos=regular
#SBATCH --array=0-1023%6

set -euo pipefail

PROJECT_NAME="multimorbidity-belief-networks"
if [ -z "${PROJECT_ROOT:-}" ]; then
	>&2 echo "Error: PROJECT_ROOT is not set."
	exit 1
fi

tag="${1:-}"
if [ -z "${tag}" ]; then
	>&2 echo "Error: no tag specified. Use first argument (YYYYMMDD-<branch-slug>-<commit-short-sha>)."
	exit 1
fi

sizes=(16 128 2048 32146)
pseudo_counts=(0.125 2 256 32768)
num_sizes="${#sizes[@]}"
num_etas="${#pseudo_counts[@]}"
num_cells=$((num_sizes * num_etas))
num_seeds=64
num_tasks=$((num_cells * num_seeds))
task_id=$((${TASK_OFFSET:-0} + ${SLURM_ARRAY_TASK_ID:-0}))
if ((task_id < 0 || task_id >= num_tasks)); then
	>&2 echo "Error: task ${task_id} is outside 0..$((num_tasks - 1))."
	exit 1
fi
seed=$((task_id % num_seeds))
cell=$((task_id / num_seeds))
eta="${pseudo_counts[$((cell / num_sizes))]}"
size="${sizes[$((cell % num_sizes))]}"

sif="${PROJECT_ROOT}/apptainer/images/${PROJECT_NAME}_${tag}_cuda.sif"
data_dir="${PROJECT_ROOT}/jobs/input"
run_dir="${PROJECT_ROOT}/runs/${tag}/10_dial/m${size}_eta${eta}/seed${seed}"

echo "TAG=${tag}"
echo "TASK=${task_id}"
echo "M_SAMPLES=${size}"
echo "PSEUDO_COUNTS=${eta}"
echo "SEED=${seed}"
echo "SIF=${sif}"
echo "DATA=${data_dir}"
echo "RUNLOG=${run_dir}/run.log"

if [ ! -e "${sif}" ]; then
	>&2 echo "Error: missing image ${sif}"
	exit 1
fi
if [ ! -f "${data_dir}/train.parquet" ]; then
	>&2 echo "Error: missing ${data_dir}/train.parquet"
	exit 1
fi
sif="$(readlink --canonicalize "${sif}")"
mkdir --parents "${run_dir}"

if [ -n "${CACHE_ROOT:-}" ]; then
	cache_root="${CACHE_ROOT}"
elif [ -d "$(dirname "${PROJECT_ROOT}")/cache" ]; then
	cache_root="$(dirname "${PROJECT_ROOT}")/cache"
else
	cache_root="${PROJECT_ROOT}/apptainer"
fi
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${cache_root}/apptainer}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${cache_root}/tmp}"
export TMPDIR="${TMPDIR:-${APPTAINER_TMPDIR}}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${cache_root}/xdg}"
mkdir --parents "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}" "${XDG_CACHE_HOME}"

devices="$(apptainer exec --nv --contain "${sif}" python3 -c 'import jax; print(jax.devices())')"
echo "JAX_DEVICES=${devices}"
case "${devices}" in
	*cuda* | *Cuda* | *gpu* | *Gpu*) ;;
	*)
		>&2 echo "Error: JAX did not see a GPU (${devices})."
		if [ -n "${SLURM_ARRAY_JOB_ID:-}" ]; then
			>&2 echo "Holding pending tasks of array ${SLURM_ARRAY_JOB_ID}."
			scontrol hold "${SLURM_ARRAY_JOB_ID}"
		fi
		exit 1
		;;
esac

apptainer exec \
	--bind "/local/${SLURM_JOB_ID}:/local/${SLURM_JOB_ID}" \
	--bind "${data_dir}:/data" \
	--bind "${run_dir}:/out" \
	--bind "${XDG_CACHE_HOME}:/cache" \
	--contain \
	--nv \
	--env HOME=/cache \
	--env XDG_CACHE_HOME=/cache \
	--env JAX_ENABLE_X64=True \
	"${sif}" \
	sh -c "ulimit -n 4096 && python3 /app/analysis/10_dial.py --dataset=/data --config.M_SAMPLES='${size}' --pseudo_counts='${eta}' --seed='${seed}' --output=/out/marginal.tsv" \
	2>&1 | tee "${run_dir}/run.log"
