from typing import Dict, List
import torch
import numpy as np
import zarr
import os
import shutil
from filelock import FileLock
from threadpoolctl import threadpool_limits
from omegaconf import OmegaConf
import copy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.common.normalize_util import (
    get_range_normalizer_from_stat,
    get_image_range_normalizer,
    get_identity_normalizer_from_stat,
    array_to_stats
)


class G1Dex3ImageDataset(BaseImageDataset):
    """
    G1 + DEX3 (28D joint angle) 용 Diffusion Policy image dataset.

    real_pusht_image_dataset.RealPushTImageDataset 를 기반으로 하되, 본인 케이스에 맞게:
      - pusht 의 action 2D/6D assert 제거 → 임의 차원 joint(예 28D) 지원.
      - zarr 를 *직접 로드* (convert_to_dp.py 가 LeRobot→zarr 로 이미 생성한 것).
        pusht 는 real_data_to_replay_buffer(DP 수집 형식)를 호출하지만, 본인은
        G1_Teleop_Datacollection(LeRobot v2) 데이터를 convert_to_dp.py 로 변환하므로
        이미 완성된 zarr 를 그대로 읽음.
      - shape_meta 의 obs 키(state/camera_0/1/2) == zarr data 키와 일치해야 함.

    근거 (실제 DP 코드 정독):
      - ReplayBuffer 구조: data/{각 키}, meta/episode_ends (replay_buffer.py L95-99 invariant).
      - SequenceSampler + horizon/pad 로 시퀀스 샘플 (real_pusht_image_dataset 와 동일).
      - __getitem__ 출력: obs(rgb는 T,C,H,W float32/255 / lowdim은 T,D float32), action(T,Da).
      - normalizer: action/lowdim 은 range fit, image 는 get_image_range_normalizer.

    dataset_path: convert_to_dp.py 가 만든 .zarr 디렉토리 경로.
    """
    def __init__(self,
            shape_meta: dict,
            dataset_path: str,
            horizon=1,
            pad_before=0,
            pad_after=0,
            n_obs_steps=None,
            n_latency_steps=0,
            use_cache=False,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            delta_action=False,
        ):
        assert os.path.isdir(dataset_path), f"zarr 경로 없음: {dataset_path}"

        # zarr 직접 로드 (이미 convert_to_dp.py 로 생성됨)
        # use_cache: shape_meta 해시로 캐시(.zarr.zip) 만들어 재로딩 가속(선택).
        replay_buffer = None
        if use_cache:
            import json, hashlib
            shape_meta_json = json.dumps(OmegaConf.to_container(shape_meta), sort_keys=True)
            shape_meta_hash = hashlib.md5(shape_meta_json.encode('utf-8')).hexdigest()
            cache_zarr_path = os.path.join(dataset_path, shape_meta_hash + '.cache.zarr.zip')
            cache_lock_path = cache_zarr_path + '.lock'
            print('Acquiring lock on cache.')
            with FileLock(cache_lock_path):
                if not os.path.exists(cache_zarr_path):
                    print('Cache does not exist. Loading zarr from disk and caching.')
                    src = ReplayBuffer.create_from_path(dataset_path, mode='r')
                    replay_buffer = ReplayBuffer.copy_from_store(
                        src_store=src.root.store, store=zarr.MemoryStore())
                    with zarr.ZipStore(cache_zarr_path) as zip_store:
                        replay_buffer.save_to_store(store=zip_store)
                else:
                    print('Loading cached ReplayBuffer from Disk.')
                    with zarr.ZipStore(cache_zarr_path, mode='r') as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(
                            src_store=zip_store, store=zarr.MemoryStore())
        else:
            src = ReplayBuffer.create_from_path(dataset_path, mode='r')
            replay_buffer = ReplayBuffer.copy_from_store(
                src_store=src.root.store, store=zarr.MemoryStore())

        # delta_action: action 을 이전 프레임 대비 상대값으로 (선택). 기본 False(절대 joint).
        if delta_action:
            actions = replay_buffer['action'][:]
            episode_ends = replay_buffer.episode_ends[:]
            actions_diff = np.zeros_like(actions)
            for i in range(len(episode_ends)):
                start = 0 if i == 0 else episode_ends[i-1]
                end = episode_ends[i]
                # 에피소드 내 상대 (첫 프레임은 0)
                actions_diff[start+1:end] = np.diff(actions[start:end], axis=0)
            replay_buffer['action'][:] = actions_diff

        # shape_meta 파싱 → rgb / lowdim 키 분리
        rgb_keys = list()
        lowdim_keys = list()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            obs_type = attr.get('type', 'low_dim')
            if obs_type == 'rgb':
                rgb_keys.append(key)
            elif obs_type == 'low_dim':
                lowdim_keys.append(key)

        # 키가 zarr 에 실제로 있는지 검증 (오타/불일치 조기 발견)
        for key in rgb_keys + lowdim_keys + ['action']:
            assert key in replay_buffer, (
                f"shape_meta 키 '{key}' 가 zarr data 에 없음. "
                f"zarr 키: {list(replay_buffer.keys())}")

        # val/train 분할
        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed)

        sampler = SequenceSampler(
            replay_buffer=replay_buffer,
            sequence_length=horizon + n_latency_steps,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask)

        self.replay_buffer = replay_buffer
        self.sampler = sampler
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.val_mask = val_mask
        self.horizon = horizon
        self.n_latency_steps = n_latency_steps
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon + self.n_latency_steps,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=self.val_mask)
        val_set.val_mask = ~self.val_mask
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()
        # action (28D joint) — range 정규화
        normalizer['action'] = SingleFieldLinearNormalizer.create_fit(
            self.replay_buffer['action'])
        # lowdim obs (state 28D)
        for key in self.lowdim_keys:
            normalizer[key] = SingleFieldLinearNormalizer.create_fit(
                self.replay_buffer[key])
        # image — [0,1] range
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        # replay_buffer['action'] 은 zarr.Array (store=MemoryStore backend).
        # torch.from_numpy 는 np.ndarray 만 받으므로 [:] 로 numpy 로 변환.
        return torch.from_numpy(self.replay_buffer['action'][:])

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)
        T_slice = slice(self.n_obs_steps)

        obs_dict = dict()
        for key in self.rgb_keys:
            # (T,H,W,C) uint8 → (T,C,H,W) float32 / 255
            obs_dict[key] = np.moveaxis(data[key][T_slice], -1, 1).astype(np.float32) / 255.
            del data[key]
        for key in self.lowdim_keys:
            obs_dict[key] = data[key][T_slice].astype(np.float32)
            del data[key]

        action = data['action'].astype(np.float32)
        if self.n_latency_steps > 0:
            action = action[self.n_latency_steps:]

        torch_data = {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(action),
        }
        return torch_data
