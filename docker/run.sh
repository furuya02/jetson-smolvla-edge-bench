#!/usr/bin/env bash
# Launch the SmolVLA-on-Jetson container.
#
# Usage:
#   bash docker/run.sh                    # start daemon in background (sleep infinity)
#   bash docker/run.sh exec               # docker exec -it into the running container
#   bash docker/run.sh stop               # stop and remove the container
#   bash docker/run.sh <cmd> [args...]    # run a one-shot command (auto-removed)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-jetson-smolvla-edge-bench:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-smolvla_bench}"
HF_CACHE_HOST="${HF_CACHE_HOST:-${HOME}/.cache/huggingface}"

mkdir -p "${HF_CACHE_HOST}"

COMMON_ARGS=(
    --runtime nvidia
    --network host
    --privileged
    # /dev passthrough for SO-ARM101 (USB serial: /dev/ttyUSB*) and cameras (/dev/video*).
    # --privileged covers most cases; explicit mount also handles hot-plug propagation.
    -v /dev:/dev
    -v "${REPO_ROOT}:/workspace/jetson-smolvla-edge-bench"
    -v "${HF_CACHE_HOST}:/root/.cache/huggingface"
    -v /usr/bin/tegrastats:/usr/bin/tegrastats:ro
    -v /usr/sbin/nvpmodel:/usr/sbin/nvpmodel:ro
    -v /etc/nvpmodel:/etc/nvpmodel:ro
    -v /etc/nvpmodel.conf:/etc/nvpmodel.conf:ro
    -e HF_HOME=/root/.cache/huggingface
    -w /workspace/jetson-smolvla-edge-bench
)

case "${1:-up}" in
    up)
        if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
            echo "Container '${CONTAINER_NAME}' already exists. Use 'stop' first or 'exec' to attach."
            exit 1
        fi
        docker run -d --name "${CONTAINER_NAME}" "${COMMON_ARGS[@]}" "${IMAGE_TAG}" sleep infinity
        echo "Started ${CONTAINER_NAME}. Use 'bash docker/run.sh exec' to attach."
        ;;
    exec)
        docker exec -it "${CONTAINER_NAME}" bash
        ;;
    stop)
        docker stop "${CONTAINER_NAME}" >/dev/null 2>&1 || true
        docker rm "${CONTAINER_NAME}" >/dev/null 2>&1 || true
        echo "Stopped and removed ${CONTAINER_NAME}."
        ;;
    *)
        # one-shot run
        docker run --rm "${COMMON_ARGS[@]}" "${IMAGE_TAG}" "$@"
        ;;
esac
