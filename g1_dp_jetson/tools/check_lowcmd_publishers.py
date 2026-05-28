"""rt/lowcmd 에 우리 deploy 외 다른 publisher 가 있는지 확인.

근거: G1 진동/떨림 증상은 두 process 가 동시에 rt/lowcmd 발행 시 motor target 가
빠르게 alternate 해서 발생 가능. 데스크탑 ↔ Jetson 포팅 시 호스트의 다른 G1 daemon
(예: /home/unitree/Unitree-G1-Sim2Real, Odometer_service, ROS foxy g1_foxy_clean 등)
이 자동 실행 중이면 충돌.

방법: 우리 jetson_deploy 정지 상태에서 rt/lowcmd subscribe 해서 메시지가 들어오는지
관찰. 들어오면 = 외부 publisher 있음.
"""
import time
import sys
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

ChannelFactoryInitialize(0, "eth0")
print("Subscribing rt/lowcmd for 3.0s ...")

cnt = [0]
last_q_samples = []

def on_lowcmd(msg):
    cnt[0] += 1
    if cnt[0] <= 5 or cnt[0] % 200 == 0:
        # 첫 5개 + 200건마다 motor_cmd 일부 샘플 출력
        qs = [round(msg.motor_cmd[i].q, 4) for i in (15, 18, 22, 25)]   # arm 대표
        kps = [round(msg.motor_cmd[i].kp, 2) for i in (15, 18, 22, 25)]
        print(f"  #{cnt[0]}: arm q sample={qs}  kp={kps}")

sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
sub.Init(on_lowcmd, 1)

time.sleep(3.0)

print(f"\n=== Result ===")
print(f"  rt/lowcmd messages received in 3s: {cnt[0]}")
if cnt[0] > 0:
    print(f"  → ANOTHER publisher exists on rt/lowcmd  (rate ≈ {cnt[0]/3.0:.1f} Hz)")
    print(f"  → 이 publisher 가 우리 deploy 와 충돌해 모터 진동 유발 가능")
    print(f"  → 호스트에서 G1 관련 daemon 확인 필요")
    sys.exit(1)
else:
    print(f"  → No other publisher on rt/lowcmd  (정상 — 충돌 가능성 X)")
    sys.exit(0)
