#!/usr/bin/env bash
# Draw the 3x4 prior-dial figure after the `10_dial.py` restarts exist.
#
# Separate from the GPU array. Usage (on Vaxtron):
#
#   PROJECT_ROOT=... sbatch dial_figures_job.sh <tag> <run_dir> [<run_dir> ...]
#
# `tag` selects the image and the output directory
# ${PROJECT_ROOT}/runs/<tag>/11_dial_figures/. Each run directory contains
# `m<m>_eta<eta>/seed<s>/marginal.tsv` files written by `10_dial.py`. The figure
# pools the 10 highest training-set ELBO seeds in each cell.
#
# Export PROJECT_ROOT before sbatch. Point --output and --error at
# ${PROJECT_ROOT}/logs/. This script is not submitted by CI.
#
#SBATCH --job-name=mbn-dial-figures
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --qos=regular

set -euo pipefail

PROJECT_NAME="multimorbidity-belief-networks"
if [ -z "${PROJECT_ROOT:-}" ]; then
	>&2 echo "Error: PROJECT_ROOT is not set."
	exit 1
fi

tag="${1:-}"
shift || true
if [ -z "${tag}" ] || [ "$#" -lt 1 ]; then
	>&2 echo "Error: usage: dial_figures_job.sh <tag> <run_dir> [<run_dir> ...]"
	exit 1
fi

sif="${PROJECT_ROOT}/apptainer/images/${PROJECT_NAME}_${tag}_cuda.sif"
out_dir="${PROJECT_ROOT}/runs/${tag}/11_dial_figures"
if [ ! -e "${sif}" ]; then
	>&2 echo "Error: missing image ${sif}"
	exit 1
fi
sif="$(readlink --canonicalize "${sif}")"
mkdir --parents "${out_dir}"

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
mkdir --parents "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

run_args=()
for run_dir in "$@"; do
	if [ ! -e "${run_dir}" ]; then
		>&2 echo "Error: missing run path ${run_dir}"
		exit 1
	fi
	run_args+=(--runs "${run_dir}")
done

echo "TAG=${tag}"
echo "SIF=${sif}"
echo "OUTPUT=${out_dir}"
printf 'RUNS=%s\n' "$@"

# `--contain` hides the home directory, so Matplotlib needs a writable config dir.
mpl_dir="${out_dir}/.mplconfig"
mkdir --parents "${mpl_dir}"

apptainer exec \
	--bind "${PROJECT_ROOT}:${PROJECT_ROOT}" \
	--contain \
	--env MPLBACKEND=Agg \
	--env MPLCONFIGDIR="${mpl_dir}" \
	--env HOME="${out_dir}" \
	"${sif}" \
	python3 /app/analysis/11_dial_figures.py \
	--output "${out_dir}" \
	--n-best 10 \
	"${run_args[@]}"
