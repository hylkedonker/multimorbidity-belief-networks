#!/usr/bin/env bash
# One prior-dial cell (cohort size × pseudo-count η_0), on one RTX 6000.
#
# Usage (on Vaxtron), after the matching SIF exists:
#
#   sbatch dial_job.sh <tag>
#
# Task id maps onto cohort sizes × pseudo-counts (4 × 4 = 16). Throttle keeps
# two of the eight GPUs free. Override with `sbatch --array=0-15%6`.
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
#SBATCH --array=0-15%6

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
n_sizes="${#sizes[@]}"
task_id="${SLURM_ARRAY_TASK_ID:-0}"
eta="${pseudo_counts[$((task_id / n_sizes))]}"
size="${sizes[$((task_id % n_sizes))]}"

sif="${PROJECT_ROOT}/apptainer/images/${PROJECT_NAME}_${tag}_cuda.sif"
data_dir="${PROJECT_ROOT}/jobs/input"
run_dir="${PROJECT_ROOT}/runs/${tag}/13_dial/n${size}_eta${eta}"

echo "TAG=${tag}"
echo "M_SAMPLES=${size}"
echo "PSEUDO_COUNTS=${eta}"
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

devices="$(apptainer exec --nv --contain "${sif}" python3 -c 'import jax; print(jax.devices())')"
echo "JAX_DEVICES=${devices}"
case "${devices}" in
	*cuda* | *Cuda* | *gpu* | *Gpu*) ;;
	*)
		>&2 echo "Error: JAX did not see a GPU (${devices})."
		exit 1
		;;
esac

apptainer exec \
	--bind "/local/${SLURM_JOB_ID}:/local/${SLURM_JOB_ID}" \
	--bind "${data_dir}:/data" \
	--bind "${run_dir}:/out" \
	--contain \
	--nv \
	--env JAX_ENABLE_X64=True \
	"${sif}" \
	sh -c "ulimit -n 4096 && python3 /app/src/cluster/13_dial.py --dataset=/data --config.M_SAMPLES='${size}' --pseudo_counts='${eta}' --output=/out/marginal.tsv" \
	2>&1 | tee "${run_dir}/run.log"
