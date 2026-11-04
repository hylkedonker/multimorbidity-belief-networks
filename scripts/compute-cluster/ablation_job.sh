#!/usr/bin/env bash
# One ablation script at one cohort size, on one RTX 6000.
#
# Usage (on Vaxtron), after the matching SIF exists:
#
#   sbatch ablation_job.sh <tag>
#
# Task id maps onto scripts × cohort sizes (6 × 12 = 72). Throttle keeps two
# of the eight GPUs free. Override with `sbatch --array=0-71%6`.
#
# Dataset (not in git), bind-mounted at `/data`:
#   ${PROJECT_ROOT}/jobs/input/train.parquet
#
#SBATCH --job-name=mbn-ablation
#SBATCH --partition=gpu_xe7745
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --qos=regular
#SBATCH --array=0-71%6
#SBATCH --output=/groups/umcg-integralezorg/tmp04/umcg-hcdonker/clankers/multimorbidity-belief-networks/logs/%x-%A_%a.out
#SBATCH --error=/groups/umcg-integralezorg/tmp04/umcg-hcdonker/clankers/multimorbidity-belief-networks/logs/%x-%A_%a.err

set -euo pipefail

PROJECT_NAME="multimorbidity-belief-networks"
PROJECT_ROOT="/groups/umcg-integralezorg/tmp04/umcg-hcdonker/clankers/${PROJECT_NAME}"

tag="${1:-}"
if [ -z "${tag}" ]; then
	>&2 echo "Error: no tag specified. Use first argument (YYYYMMDD-<branch-slug>-<commit-short-sha>)."
	exit 1
fi

scripts=(5_baseline.py 6_lca.py 7_flat.py 8_prior.py 9_amort.py 10_cap.py)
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
echo "N_SAMPLES=${size}"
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
	--contain \
	--nv \
	--env JAX_ENABLE_X64=True \
	"${sif}" \
	python3 "/app/src/cluster/${script}" \
		--seed=42 \
		--dataset=/data \
		--config.N_SAMPLES="${size}" \
	2>&1 | tee "${run_dir}/run.log"
