#!/usr/bin/env bash
# One full-cohort CapLayer restart (`12_task.py`) on one RTX 6000.
#
# Usage (on Vaxtron), after the matching SIF exists:
#
#   sbatch task_job.sh <tag>
#
# Task id maps onto 64 seeds (`0..63`). Logs to WandB project `multimorbidity`
# using the API key in `~/.config/wandb/multimorbidity-api-key` (unless
# `WANDB_API_KEY` is already set in the environment).
#
# Dataset (not in git), bind-mounted at `/data`:
#   ${PROJECT_ROOT}/jobs/input/train.parquet
#   ${PROJECT_ROOT}/jobs/input/dev.parquet
#
# Export PROJECT_ROOT before sbatch. Point --output and --error at
# ${PROJECT_ROOT}/logs/. This script is not submitted by CI.
#
#SBATCH --job-name=mbn-task
#SBATCH --partition=gpu_xe7745
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --qos=regular
#SBATCH --array=0-63%6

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

if [ -z "${WANDB_API_KEY:-}" ]; then
	WANDB_API_KEY="$(<"${HOME}/.config/wandb/multimorbidity-api-key")"
fi
WANDB_TAGS="${WANDB_TAGS:-multimorbidity,cap,prior,direct-elbo}"

seed="${SLURM_ARRAY_TASK_ID:-0}"
sif="${PROJECT_ROOT}/apptainer/images/${PROJECT_NAME}_${tag}_cuda.sif"
data_dir="${PROJECT_ROOT}/jobs/input"
run_dir="${PROJECT_ROOT}/runs/${tag}/12_task"
log_dir="${run_dir}/seed${seed}"

echo "TAG=${tag}"
echo "SEED=${seed}"
echo "WANDB_TAGS=${WANDB_TAGS}"
echo "SIF=${sif}"
echo "DATA=${data_dir}"
echo "RUNLOG=${log_dir}/run.log"

if [ ! -e "${sif}" ]; then
	>&2 echo "Error: missing image ${sif}"
	exit 1
fi
if [ ! -f "${data_dir}/train.parquet" ]; then
	>&2 echo "Error: missing ${data_dir}/train.parquet"
	exit 1
fi
sif="$(readlink --canonicalize "${sif}")"
mkdir --parents "${run_dir}" "${log_dir}"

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

apptainer_env=(
	--env HOME=/cache
	--env XDG_CACHE_HOME=/cache
	--env JAX_ENABLE_X64=True
	--env WANDB_API_KEY="${WANDB_API_KEY}"
	--env WANDB_DIR=/out
	--env WANDB_TAGS="${WANDB_TAGS}"
)
if [ -n "${WANDB_RUN_ID:-}" ]; then
	echo "WANDB_RUN_ID=${WANDB_RUN_ID}"
	apptainer_env+=(--env "WANDB_RUN_ID=${WANDB_RUN_ID}")
fi

apptainer exec \
	--bind "/local/${SLURM_JOB_ID}:/local/${SLURM_JOB_ID}" \
	--bind "${data_dir}:/data" \
	--bind "${run_dir}:/out" \
	--bind "${XDG_CACHE_HOME}:/cache" \
	--contain \
	--nv \
	"${apptainer_env[@]}" \
	"${sif}" \
	sh -c "ulimit -n 4096 && python3 /app/analysis/12_task.py --dataset=/data --seed='${seed}' --workdir=/out" \
	2>&1 | tee "${log_dir}/run.log"
