# Franka peg-in-hole DP 학습 — v2.1 데이터셋

이 문서는 `/home/kist/diffusion_policy`(원본 Real-Stanford diffusion_policy 코드베이스)에
KIST Franka + ART peg-in-hole task의 학습 환경을 추가한 내용입니다. 외부 학습 서버로
이 폴더를 그대로 옮겨서 학습을 진행할 수 있습니다.

## 변경/추가된 파일 (총 4개, DP 본체 코드는 무수정)

| 파일 | 역할 |
|---|---|
| `diffusion_policy/config/task/franka_peg_image.yaml` | task config (shape_meta + dataset + env_runner) |
| `diffusion_policy/config/train_unet_franka_peg.yaml` | UNet workspace config |
| `diffusion_policy/config/train_dit_franka_peg.yaml` | Diffusion Transformer workspace config |
| `diffusion_policy/env_runner/dummy_real_runner.py` | real-robot 학습용 no-op env_runner |

본체 코드(workspace/policy/dataset/...)는 **수정하지 않습니다**. 원본 그대로 사용.

## 데이터셋

- 위치 (yaml 기본값): `/data2/seungsub/datasets/franka_peg_80ep_v2.1/demos.hdf5`
- 80 episodes, 26037 steps, 7.4 GB
- schema v2.1 (branch_aligned axis-angle, obs.quat derived from obs.aa)
- pro4000(`/home/kist/Polymetis_Franka_Teleop/data/diffusion_policy/franka_peg_80ep_v2.1/`)
  에서 학습 서버로 전송 후 사용

## 학습 명령

### UNet
```bash
cd /home/kist/diffusion_policy   # (서버에서는 본인 경로)
conda activate <env>             # 학습 환경 (이전: groot-finetune)
python train.py \
  --config-name=train_unet_franka_peg \
  training.device=cuda:0 \
  task.dataset.dataset_path=/data2/seungsub/datasets/franka_peg_80ep_v2.1/demos.hdf5
```

### Diffusion Transformer (DiT)
```bash
python train.py \
  --config-name=train_dit_franka_peg \
  training.device=cuda:0 \
  task.dataset.dataset_path=/data2/seungsub/datasets/franka_peg_80ep_v2.1/demos.hdf5
```

**필수 override**: yaml의 `dataset_path`는 YAML anchor(`&dataset_path`)로 두 곳에 reference
되는데, hydra가 anchor를 새 값으로 자동 갱신하지 않습니다. 따라서
`task.dataset.dataset_path=...`(중첩 경로)를 직접 override해야 합니다.

## 기존 학습 cache 삭제 권장

이전 v2 데이터(`franka_peg_80ep/demos.hdf5`)로 학습한 적이 있으면 그 cache가 
존재합니다:
```bash
rm -f /data2/seungsub/datasets/franka_peg_80ep_v2.1/demos.hdf5.zarr.zip
rm -f /data2/seungsub/datasets/franka_peg_80ep_v2.1/demos.hdf5.zarr.zip.lock
```
새 데이터를 정확히 반영하려면 cache를 지운 뒤 학습 시작 (첫 epoch에서 cache가
자동 재생성됨, ~40초 소요).

## 학습 hyperparameters

| 항목 | UNet | DiT |
|---|---|---|
| horizon | 16 | 16 |
| n_obs_steps | 2 | 2 |
| n_action_steps | 8 | 8 |
| num_inference_steps | 8 (DDIM) | 8 (DDIM) |
| crop_shape | [216, 216] | [216, 216] |
| obs_encoder_group_norm | True | True |
| batch_size | 48 | 48 |
| lr | 1e-4 | 1e-4 |
| num_epochs | 400 | 400 |
| EMA | True | True |
| topk monitor | train_loss (min, k=5) | 동일 |
| val_ratio | 0.05 | 0.05 |

이전 학습 시점과 동일. v2.1 데이터로 학습이 더 효과적인 이유는 **axis-angle 채널의
분포 std가 2.84 → 0.367 (약 7.7배 응집)** 되어 학습 난이도가 크게 낮아진 것입니다
(이전 학습된 v2 모델은 axis-angle channel이 학습 분포 평균으로 collapse하는 OOD
출력을 보였음).

## 모니터링 주안점

학습 진행 중 다음 지표를 epoch별로 추적:

- `train_loss` 감소 (전체 평균 MSE)
- `val_loss` 감소 (overfit 시점 파악 — 이전 학습은 ~100 epoch부터 overfit)
- `train_action_mse_error` (epoch마다 sample_every=5 주기로 출력) — **특히
  axis-angle channel mse가 v2 학습 대비 일찍 감소해야 함**. 만약 v2 학습과
  거의 동일하게 axis-angle channel mse가 작아지지 않는다면 데이터 외 다른 요인을
  의심.

## 학습 완료 후

상위 ckpt들(`epoch={N}-train_loss={x}.ckpt`)을 pro4000(robot 머신)으로 복사:
```bash
rsync -av --progress \
  <학습 서버>:<output_dir>/checkpoints/ \
  kist@<pro4000>:/home/kist/Polymetis_Franka_Teleop/checkpoints/dp/
```

평가 명령(pro4000):
```bash
bash ~/Polymetis_Franka_Teleop/bin/run_eval_dp.sh \
  ~/Polymetis_Franka_Teleop/checkpoints/dp/<new ckpt>.ckpt \
  --max_duration 60 2>&1 | tee /tmp/eval_v2.1_new.log
```

평가 코드는 v2.1 데이터 schema에 완전히 일치하도록 작성됨:
- `obs.aa`: PoseInterpolator + axis-x≥0 alt-branch flip
- `obs.quat = R.from_rotvec(obs.aa).as_quat()` (single source)
- image: BGR → cvtColor RGB → PIL.BILINEAR resize 224 → /255
- ART gripper: close_width=0.0, force=60N (spec과 일치)
