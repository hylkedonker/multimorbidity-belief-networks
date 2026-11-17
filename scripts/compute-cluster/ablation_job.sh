#!/usr/bin/env bash
# One ablation script at one cohort size, on one RTX 6000.
#
# Usage (on Vaxtron), after the matching SIF exists:
#
#   sbatch ablation_job.sh <tag>
#
# Task id maps onto scripts × cohort sizes (7 × 12 = 84). Throttle keeps two
# of the eight GPUs free. Override with `sbatch --array=0-83%6`.
#
# Dataset (not in git), bind-mounted at `/data`:
#   ${PROJECT_ROOT}/jobs/input/train.parquet
#
# Export PROJECT_ROOT before sbatch. Point --output and --error at
# ${PROJECT_ROOT}/logs/. This script is not submitted by CI.
#
#SBATCH --job-name=mbn-ablation
#SBATCH --partition=gpu_xe7745
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --qos=regular
#SBATCH --array=0-83%6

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

scripts=(02_baseline.py 03_lca.py 04_flat.py 05_prior.py 06_amort.py 07_cap.py 08_uniform.py)
sizes=(16 32 64 128 256 512 1024 2048 4096 8192 16384 32146)
n_sizes="${#sizes[@]}"
task_id="${SLURM_ARRAY_TASK_ID:-0}"
script="${scripts[$((task_id / n_sizes))]}"
size="${sizes[$((task_id % n_sizes))]}"
stem="${script%.py}"

sif="${PROJECT_ROOT}/apptainer/images/${PROJECT_NAME}_${tag}_cuda.sif"
data_dir="${PROJECT_ROOT}/jobs/input"
run_dir="${PROJECT_ROOT}/runs/${tag}/${stem}/n${size}"

echo "TAG=${tag}"
echo "SCRIPT=${script}"
echo "M_SAMPLES=${size}"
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
	--bind "${XDG_CACHE_HOME}:/cache" \
	--contain \
	--nv \
	--env HOME=/cache \
	--env XDG_CACHE_HOME=/cache \
	--env JAX_ENABLE_X64=True \
	"${sif}" \
	sh -c "ulimit -n 4096 && python3 '/app/analysis/${script}' --dataset=/data --config.M_SAMPLES='${size}'" \
	2>&1 | tee "${run_dir}/run.log"
