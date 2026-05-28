#!/usr/bin/env bash
# Launch the g1-dp-jetson container.
# 기본은 interactive bash. 명령을 인자로 주면 그 명령 실행.
#
# 호스트 워크스페이스 (/home/unitree/g1_dp_jetson_ws) 가 컨테이너 /workspace 에 mount —
# 컨테이너가 종료돼도 코드/ckpt/로그는 그대로 유지된다.
#
# Examples:
#   ./run.sh                                       # bash 진입
#   ./run.sh python3 -c "import torch; print(torch.cuda.is_available())"
#   ./run.sh python3 jetson_deploy.py --help       # (Phase 3 산출물)

set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-g1-dp-jetson}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
WORKSPACE_HOST="${WORKSPACE_HOST:-/home/unitree/g1_dp_jetson_ws}"
WORKSPACE_CONTAINER="${WORKSPACE_CONTAINER:-/workspace}"
CONTAINER_NAME="${CONTAINER_NAME:-g1-dp-jetson}"

# 워크스페이스 폴더가 없으면 만든다 (영속 저장소).
if [[ ! -d "${WORKSPACE_HOST}" ]]; then
    echo "[run] creating ${WORKSPACE_HOST}"
    mkdir -p "${WORKSPACE_HOST}"
fi

# 동일 이름 컨테이너가 떠 있으면 그곳에 exec 진입 (재진입 편의).
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    state=$(docker inspect -f '{{.State.Status}}' "${CONTAINER_NAME}")
    if [[ "${state}" == "running" ]]; then
        echo "[run] exec 진입 (기존 컨테이너 ${CONTAINER_NAME})"
        exec docker exec -it "${CONTAINER_NAME}" "${@:-/bin/bash}"
    else
        echo "[run] 기존 종료된 컨테이너 제거 (${state})"
        docker rm "${CONTAINER_NAME}" >/dev/null
    fi
fi

# X11 (선택 — 헤드리스면 미사용). DISPLAY 변수가 있으면 mount.
X11_ARGS=()
if [[ -n "${DISPLAY:-}" ]] && [[ -d /tmp/.X11-unix ]]; then
    X11_ARGS=(-e DISPLAY="${DISPLAY}" -v /tmp/.X11-unix:/tmp/.X11-unix)
fi

# USB (RealSense) — /dev/bus/usb 패스스루. udev rule 없이도 동작.
# DDS multicast 도달 위해 --network host 필수.
# /workspace/unitree_sdk2_python 가 호스트의 /home/unitree/unitree_sdk2_python 절대경로
# symlink 라서, 컨테이너에서 동일 절대경로가 보여야 resolve 됨 → 그 경로도 같이 mount.
SDK_HOST_PATH="${SDK_HOST_PATH:-/home/unitree/unitree_sdk2_python}"
SDK_MOUNT_ARGS=()
if [[ -d "${SDK_HOST_PATH}" ]]; then
    SDK_MOUNT_ARGS=(-v "${SDK_HOST_PATH}:${SDK_HOST_PATH}:ro")
fi

# WANDB_MODE=offline: wandb 가 diffusion_policy workspace 에서 모듈 레벨로 import 되지만
# 네트워크/계정 없이도 동작하게.

## RealSense USB 패스스루:
##   --device /dev/bus/usb 만으로는 pyrealsense2 가 /dev/video*, /dev/media*
##   접근 못 해 0 devices 로 인식됨 (실측). Jetson Docker 표준은 --privileged +
##   -v /dev:/dev 조합. cgroup 디바이스 화이트리스트 + device 노드 가시성 둘 다 확보.
##   --privileged 가 부담스러우면 --device-cgroup-rule='c 81:* rmw' +
##   --device-cgroup-rule='c 189:* rmw' + -v /dev:/dev 로 분해 가능.
docker run \
    --rm \
    -it \
    --name "${CONTAINER_NAME}" \
    --runtime nvidia \
    --network host \
    --privileged \
    -v /dev:/dev \
    -v "${WORKSPACE_HOST}:${WORKSPACE_CONTAINER}" \
    "${SDK_MOUNT_ARGS[@]}" \
    -e PYTHONPATH="${WORKSPACE_CONTAINER}/g1_dp_jetson:${WORKSPACE_CONTAINER}/diffusion_policy:${WORKSPACE_CONTAINER}/unitree_sdk2_python" \
    -e WANDB_MODE=offline \
    -w "${WORKSPACE_CONTAINER}/g1_dp_jetson" \
    "${X11_ARGS[@]}" \
    "${IMAGE_NAME}:${IMAGE_TAG}" \
    "${@:-/bin/bash}"
