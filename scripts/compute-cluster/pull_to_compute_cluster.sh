#!/usr/bin/env bash
# Pull the CUDA image from GHCR and convert it to an Apptainer SIF.
#
# Usage (on Vaxtron):
#
#   PROJECT_ROOT=... sbatch --wait \
#     --output="${PROJECT_ROOT}/logs/%x-%j.out" \
#     --error="${PROJECT_ROOT}/logs/%x-%j.err" \
#     pull_to_compute_cluster.sh <tag> [link_latest]
#
# Tag format: YYYYMMDD-<branch-slug>-<commit-short-sha>
# The Docker tag is the last hyphen field (the commit short SHA).
# `link_latest` is 1 only for `main`, which updates the `_latest_cuda.sif` pointer.
#
# Image conversion does not use a GPU. Training requests `gpu_xe7745`.
#
# Optional registry login, mode 600, removed after they are read:
#   ${PROJECT_ROOT}/apptainer/.ghcr_user
#   ${PROJECT_ROOT}/apptainer/.ghcr_token
#
#SBATCH --job-name=mbn-apptainer-pull
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --qos=regular
#SBATCH --tmp=200G

set -euo pipefail

PROJECT_NAME="multimorbidity-belief-networks"
IMAGE_REGISTRY="ghcr.io/hylkedonker/${PROJECT_NAME}"
if [ -z "${PROJECT_ROOT:-}" ]; then
	>&2 echo "Error: PROJECT_ROOT is not set."
	exit 1
fi

tag="${1:-}"
link_latest="${2:-0}"
if [ -z "${tag}" ]; then
	>&2 echo "Error: no tag specified. Use first argument (YYYYMMDD-<branch-slug>-<commit-short-sha>)."
	exit 1
fi
commit_short_sha="${tag##*-}"
if [ -z "${commit_short_sha}" ] || [ "${commit_short_sha}" = "${tag}" ]; then
	>&2 echo "Error: tag '${tag}' does not end with a commit-short-sha."
	exit 1
fi

apptainer_dir="${PROJECT_ROOT}/apptainer/images"
if [ -n "${CACHE_ROOT:-}" ]; then
	cache_root="${CACHE_ROOT}"
elif [ -d "$(dirname "${PROJECT_ROOT}")/cache" ]; then
	cache_root="$(dirname "${PROJECT_ROOT}")/cache"
else
	cache_root="${PROJECT_ROOT}/apptainer"
fi
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${cache_root}/apptainer}"
if [ -n "${TMPDIR:-}" ] && [ -d "${TMPDIR}" ]; then
	export APPTAINER_TMPDIR="${TMPDIR}"
else
	export APPTAINER_TMPDIR="${cache_root}/tmp"
fi
mkdir --parents "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}" "${apptainer_dir}" "${PROJECT_ROOT}/logs"

# Apptainer 1.5 + ptrace_scope=2: skip proot for mksquashfs.
# https://github.com/apptainer/apptainer/issues/3560
export APPTAINER_IGNORE_PROOT=1

user_file="${PROJECT_ROOT}/apptainer/.ghcr_user"
token_file="${PROJECT_ROOT}/apptainer/.ghcr_token"
if [ -f "${token_file}" ]; then
	APPTAINER_DOCKER_USERNAME="$(cat "${user_file}")"
	APPTAINER_DOCKER_PASSWORD="$(cat "${token_file}")"
	export APPTAINER_DOCKER_USERNAME APPTAINER_DOCKER_PASSWORD
	rm -f "${user_file}" "${token_file}"
fi

image_ref="${IMAGE_REGISTRY}/cuda:${commit_short_sha}"
sif="${apptainer_dir}/${PROJECT_NAME}_${tag}_cuda.sif"
echo "TAG=${tag}"
echo "commit_short_sha=${commit_short_sha}"
echo "IMAGE_REF=${image_ref}"
echo "SIF=${sif}"

apptainer build \
	--force \
	--mksquashfs-args "-processors 4 -mem 8G" \
	"${sif}" \
	"docker://${image_ref}"

if [ "${link_latest}" = "1" ]; then
	ln --symbolic --force \
		"${sif}" \
		"${apptainer_dir}/${PROJECT_NAME}_latest_cuda.sif"
fi
ls -lh "${sif}"
