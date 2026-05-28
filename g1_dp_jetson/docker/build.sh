#!/usr/bin/env bash
# Build g1-dp-jetson Docker image on Jetson.
# Run on the Jetson host (ssh unitree@192.168.123.164).

set -euo pipefail
# 추가: pipefail 가 이미 있어 docker build 실패 시 tee 가 0 반환해도 전체 실패 처리됨.
# (이전 빌드에서 tee 가 가려 background task 가 exit 0 으로 보고된 이슈 방지)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="${IMAGE_NAME:-g1-dp-jetson}"
IMAGE_TAG="${IMAGE_TAG:-r35.3.1}"

echo "[build] Building ${IMAGE_NAME}:${IMAGE_TAG}"
echo "[build] context: ${SCRIPT_DIR}"
cd "${SCRIPT_DIR}"

# 빌드 인자: cyclonedds 버전 override 가능
CYCLONEDDS_VERSION="${CYCLONEDDS_VERSION:-0.10.5}"

docker build \
    --build-arg CYCLONEDDS_VERSION="${CYCLONEDDS_VERSION}" \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -t "${IMAGE_NAME}:latest" \
    -f Dockerfile \
    .

echo "[build] OK — ${IMAGE_NAME}:${IMAGE_TAG} + :latest"
docker images "${IMAGE_NAME}" | head -5
