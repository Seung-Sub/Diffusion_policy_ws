#!/usr/bin/env bash
# Jetson 호스트의 워크스페이스(/home/unitree/g1_dp_jetson_ws)를 부트스트랩.
# - g1_dp_jetson/  : 이번 프로젝트 (이미 rsync 로 복사된 위치 가정)
# - diffusion_policy/ : DP 원본 (데스크탑에서 scp)
# - unitree_sdk2_python/ : 기존 /home/unitree/unitree_sdk2_python symlink
# - ckpts/ : 학습된 .ckpt (사용자가 별도 scp)
# - logs/  : 컨테이너 런타임 로그
#
# 1회만 실행. 이미 만들어진 항목은 건너뛴다.

set -euo pipefail

WS="${WS:-/home/unitree/g1_dp_jetson_ws}"
SDK_HOST_SRC="${SDK_HOST_SRC:-/home/unitree/unitree_sdk2_python}"

mkdir -p "${WS}"
mkdir -p "${WS}/ckpts"
mkdir -p "${WS}/logs"

if [[ ! -e "${WS}/unitree_sdk2_python" ]]; then
    if [[ -d "${SDK_HOST_SRC}" ]]; then
        echo "[bootstrap] symlink ${SDK_HOST_SRC} → ${WS}/unitree_sdk2_python"
        ln -s "${SDK_HOST_SRC}" "${WS}/unitree_sdk2_python"
    else
        echo "[bootstrap] WARN: ${SDK_HOST_SRC} not found — clone fallback"
        git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python.git \
            "${WS}/unitree_sdk2_python"
    fi
fi

if [[ ! -d "${WS}/g1_dp_jetson" ]]; then
    echo "[bootstrap] ERROR: ${WS}/g1_dp_jetson 가 비어 있음."
    echo "[bootstrap] 데스크탑에서:"
    echo "  rsync -avz --exclude='.git/' /home/kist/g1_dp_jetson/ \\"
    echo "      unitree@192.168.123.164:${WS}/g1_dp_jetson/"
    exit 1
fi

if [[ ! -d "${WS}/diffusion_policy" ]]; then
    echo "[bootstrap] WARN: ${WS}/diffusion_policy 미존재."
    echo "[bootstrap] 데스크탑에서:"
    echo "  rsync -avz --exclude='.git/' --exclude='data/' --exclude='*.zarr' \\"
    echo "      /home/kist/diffusion_policy/ \\"
    echo "      unitree@192.168.123.164:${WS}/diffusion_policy/"
fi

echo "[bootstrap] workspace layout:"
ls -la "${WS}/"
