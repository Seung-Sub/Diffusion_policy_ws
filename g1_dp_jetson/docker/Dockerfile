# g1_dp_jetson — Jetson Orin NX (JetPack 5.1.1 / L4T R35.3.1) DP deploy 컨테이너.
#
# Base: dustynv/l4t-pytorch:r35.3.1  → torch 2.0.0+nv23.05, torchvision 0.15.1,
#                                       CUDA 11.4, cuDNN, TensorRT 8.5.2.2, OpenCV 4.5.0
#
# 이미지는 stateless: 시스템 + Python 의존성만 포함. 모든 변경 가능 자원(코드,
# ckpt, 로그)은 호스트 /home/unitree/g1_dp_jetson_ws 를 bind-mount 한 /workspace 에서 다룬다.
#
# Build:  docker/build.sh   (Jetson 에서 실행)
# Run  :  docker/run.sh     (Jetson 에서 실행)

FROM dustynv/l4t-pytorch:r35.3.1

ARG DEBIAN_FRONTEND=noninteractive

# -----------------------------------------------------------------------------
# 1) System packages — cyclonedds C build deps + RealSense USB + 기본 도구
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        pkg-config \
        libusb-1.0-0-dev \
        libudev-dev \
        libssl-dev \
        bison \
        flex \
        wget \
        ca-certificates \
        sudo \
        vim-tiny \
        less \
        net-tools \
        iputils-ping \
        usbutils \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 2) Eclipse Cyclone DDS — Unitree SDK 가 의존하는 DDS C 라이브러리
#    (PyPI cyclonedds 패키지는 build 시 이 C lib 를 찾는다.)
# -----------------------------------------------------------------------------
ARG CYCLONEDDS_VERSION=0.10.5
RUN git clone --depth 1 --branch ${CYCLONEDDS_VERSION} \
        https://github.com/eclipse-cyclonedds/cyclonedds.git /tmp/cyclonedds \
    && cd /tmp/cyclonedds \
    && mkdir build && cd build \
    && cmake -DCMAKE_INSTALL_PREFIX=/usr/local \
             -DBUILD_IDLC=ON \
             -DBUILD_EXAMPLES=OFF \
             -DBUILD_TESTING=OFF \
             -DENABLE_SECURITY=NO \
             -DENABLE_SSL=NO \
             -DCMAKE_BUILD_TYPE=Release \
             .. \
    && make -j$(nproc) \
    && make install \
    && ldconfig \
    && cd / && rm -rf /tmp/cyclonedds

ENV CYCLONEDDS_HOME=/usr/local

# -----------------------------------------------------------------------------
# 2.5) 추가 system deps — robomimic transitive (h5py 가 libhdf5-dev 요구).
#       별도 RUN 레이어: cyclonedds 빌드 캐시 보존.
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 3) Python deps — DP 추론 + DDS + RealSense
#    NOTE: torch/torchvision/numpy/opencv 는 base image 에 이미 있음 — 건들지 않음.
# -----------------------------------------------------------------------------
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --upgrade pip wheel setuptools \
    && python3 -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# -----------------------------------------------------------------------------
# 3.5) logging_mp alias shim — PyPI logging-mp 0.2.1 은 getLogger/basicConfig 만
#       제공하지만 본 코드(hand_control/robot_hand_dex3.py 등) 는 snake_case
#       get_logger/basic_config 사용. 데스크탑 INSTALL.md §4-5 의 패치를 image
#       에 적용 (새 RUN 레이어 → 기존 pip 캐시 유지).
# -----------------------------------------------------------------------------
RUN python3 -c "import logging_mp, os; fn=os.path.join(os.path.dirname(logging_mp.__file__), '__init__.py'); txt=open(fn).read(); add=''; \
  add += '' if 'get_logger = getLogger' in txt else '\nget_logger = getLogger\n'; \
  add += '' if 'basic_config = basicConfig' in txt else 'basic_config = basicConfig\n'; \
  (open(fn,'a').write(add) if add else None); \
  print('logging_mp aliases:', open(fn).read().splitlines()[-2:])"

# -----------------------------------------------------------------------------
# 4) Runtime workspace + entrypoint
# -----------------------------------------------------------------------------
# /workspace 는 docker run 시 호스트 폴더가 bind-mount 됨 (코드/ckpt 영속).
WORKDIR /workspace/g1_dp_jetson

# PYTHONPATH 는 docker run 의 -e 로 주입 (소스 위치 변경 유연).
# 기본값은 같지만, --env 로 덮어쓸 수 있음.
ENV PYTHONPATH=/workspace/g1_dp_jetson:/workspace/diffusion_policy:/workspace/unitree_sdk2_python

# bash 진입 시 환경 표시 (디버깅 보조). entrypoint 없음 — docker run 에서 명령 지정.
RUN echo 'echo "[g1-dp-jetson] container ready. python3 $(python3 --version), torch $(python3 -c \"import torch;print(torch.__version__)\")"' > /etc/profile.d/g1_dp_banner.sh

CMD ["/bin/bash", "-l"]
