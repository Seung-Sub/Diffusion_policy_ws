#!/usr/bin/env bash
# 비대화식 (no -it) docker run helper.
# run.sh 와 동등한 mount/env 를 적용하되 ssh 비대화 환경에서도 동작.
#
# Examples:
#   ./run_in_docker.sh python3 -m quant_exp.measure_all_jetson
#   ./run_in_docker.sh bash -c "ls -la /workspace/diffusion_policy/quant/"
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-g1-dp-jetson}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
WORKSPACE_HOST="${WORKSPACE_HOST:-/home/unitree/g1_dp_jetson_ws}"
SDK_HOST_PATH="${SDK_HOST_PATH:-/home/unitree/unitree_sdk2_python}"

SDK_MOUNT_ARGS=()
if [[ -d "${SDK_HOST_PATH}" ]]; then
    SDK_MOUNT_ARGS=(-v "${SDK_HOST_PATH}:${SDK_HOST_PATH}:ro")
fi

# TRT CLI 도 사용 가능하도록 PATH 에 추가.
TRTEXEC_PATH="/usr/src/tensorrt/bin"

docker run --rm \
    --runtime nvidia \
    --network host \
    --privileged \
    -v /dev:/dev \
    -v "${WORKSPACE_HOST}:/workspace" \
    "${SDK_MOUNT_ARGS[@]}" \
    -e PYTHONPATH="/workspace/g1_dp_jetson:/workspace/diffusion_policy:/workspace/unitree_sdk2_python" \
    -e PATH="${TRTEXEC_PATH}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    -e WANDB_MODE=offline \
    -w /workspace/g1_dp_jetson \
    "${IMAGE_NAME}:${IMAGE_TAG}" \
    "${@:-bash}"
