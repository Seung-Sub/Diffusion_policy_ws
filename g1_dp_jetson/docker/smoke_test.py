"""g1_dp_jetson 컨테이너 smoke test (Phase 3 cleanup 후 신구조 기반).

컨테이너 내부에서 실행:
    bash docker/run.sh python3 docker/smoke_test.py
or
    docker run --rm --runtime nvidia --network host --device /dev/bus/usb \
        -v /home/unitree/g1_dp_jetson_ws:/workspace \
        -v /home/unitree/unitree_sdk2_python:/home/unitree/unitree_sdk2_python:ro \
        -e PYTHONPATH=/workspace/g1_dp_jetson:/workspace/diffusion_policy:/workspace/unitree_sdk2_python \
        -e WANDB_MODE=offline \
        -w /workspace/g1_dp_jetson \
        g1-dp-jetson:latest python3 docker/smoke_test.py
"""
import importlib
import os
import sys

OK = 0
FAIL = 0


def chk(name: str) -> bool:
    global OK, FAIL
    try:
        m = importlib.import_module(name)
        v = getattr(m, "__version__", "?")
        print(f"  {name:50s} OK   {v}")
        OK += 1
        return True
    except Exception as e:
        print(f"  {name:50s} FAIL {type(e).__name__}: {str(e)[:80]}")
        FAIL += 1
        return False


def chk_from(module: str, names: str, label: str) -> bool:
    global OK, FAIL
    try:
        m = importlib.import_module(module)
        for n in names.split(","):
            getattr(m, n.strip())
        print(f"  {label:50s} OK")
        OK += 1
        return True
    except Exception as e:
        print(f"  {label:50s} FAIL {type(e).__name__}: {str(e)[:80]}")
        FAIL += 1
        return False


print("=== Python ===")
print(f"  python   : {sys.version.split(chr(10))[0]}")
print(f"  WANDB_MODE={os.environ.get('WANDB_MODE')}")

print("=== Core (base image) ===")
chk("torch"); chk("torchvision")
import torch  # noqa
print(f"  torch.cuda.is_available()                         : {torch.cuda.is_available()}")
print(f"  torch.version.cuda                                : {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"  torch.cuda.get_device_name(0)                     : {torch.cuda.get_device_name(0)}")
    free, total = torch.cuda.mem_get_info()
    print(f"  GPU free / total                                  : {free/1e9:.2f} / {total/1e9:.2f} GB")
chk("tensorrt"); chk("numpy"); chk("cv2")

print("=== DP deps ===")
for p in ["scipy", "dill", "hydra", "omegaconf", "diffusers", "einops",
          "robomimic", "numba", "zarr", "numcodecs", "h5py", "yaml",
          "logging_mp", "wandb", "pandas"]:
    chk(p)

print("=== DDS / RealSense ===")
chk("cyclonedds")
chk("pyrealsense2")
import pyrealsense2 as rs
ctx = rs.context()
devs = list(ctx.query_devices())
print(f"  RealSense devices visible                         : {len(devs)}")
for d in devs:
    print(f"    - {d.get_info(rs.camera_info.name)} sn={d.get_info(rs.camera_info.serial_number)}")

print("=== logging_mp alias ===")
import logging_mp
print(f"  logging_mp.get_logger  = {logging_mp.get_logger}")
print(f"  logging_mp.basic_config= {logging_mp.basic_config}")

print("=== Mounted sources (host bind-mount) ===")
chk_from("unitree_sdk2py.core.channel",
         "ChannelPublisher,ChannelSubscriber,ChannelFactoryInitialize",
         "unitree_sdk2py.core.channel")
chk_from("unitree_sdk2py.idl.unitree_hg.msg.dds_",
         "LowCmd_,LowState_,HandCmd_,HandState_",
         "unitree_sdk2py IDL (LowCmd/LowState/HandCmd/HandState)")
chk_from("diffusion_policy.workspace.train_diffusion_unet_image_workspace",
         "TrainDiffusionUnetImageWorkspace",
         "diffusion_policy.workspace TrainDiffusionUnetImageWorkspace")

print("=== g1_dp_jetson 신구조 ===")
chk_from("backends", "DPBackend", "backends.DPBackend Protocol")
chk_from("backends.pytorch_dp", "PyTorchDPBackend", "backends.pytorch_dp.PyTorchDPBackend")
chk_from("threads.shared",
         "RobotState,FrameSnap,FrameSnapBundle,SharedAction,ControlEvents,SharedBundle",
         "threads.shared (state/frame/action/events/bundle)")
chk_from("threads.camera", "CameraThread", "threads.camera.CameraThread")
chk_from("threads.g1_ctrl", "G1ControlThread", "threads.g1_ctrl.G1ControlThread")
chk_from("threads.dex3", "Dex3Thread", "threads.dex3.Dex3Thread")
chk_from("threads.dp_inference",
         "DPInferenceThread,_bgr_to_rgb_chw01,_upsample,_dp_chunk_split",
         "threads.dp_inference (Thread + helpers)")
chk_from("hand_control.dex3_constants",
         "Dex3_Num_Motors,kTopicDex3LeftCommand,Dex3_1_Left_JointIndex,_RIS_Mode",
         "hand_control.dex3_constants")
chk_from("g1_control.g1_whole_control", "G1_29_ArmController",
         "g1_control.g1_whole_control.G1_29_ArmController")
chk_from("utils.rate", "Rate", "utils.rate.Rate")

print("=== jetson_deploy ===")
# argparse 동작은 별도 (--help) 로 검증되었으니 여기선 import 만.
chk_from("jetson_deploy", "main,_parse_args", "jetson_deploy main/_parse_args")

print()
print(f"=== Summary: {OK} OK / {FAIL} FAIL ===")
sys.exit(0 if FAIL == 0 else 1)
