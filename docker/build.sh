#!/usr/bin/env bash
# Build the SmolVLA-on-Jetson Docker image.
# Run from the repository root: `bash docker/build.sh`

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-jetson-smolvla-edge-bench:latest}"

cd "${REPO_ROOT}"

docker build \
    -t "${IMAGE_TAG}" \
    -f docker/Dockerfile \
    .

echo
echo "Built image: ${IMAGE_TAG}"
docker images "${IMAGE_TAG%:*}"
