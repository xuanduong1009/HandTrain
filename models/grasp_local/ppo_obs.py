from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch


def concat_low_dim(obs: Dict[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    parts = [np.asarray(obs[key], dtype=np.float32).reshape(-1) for key in keys]
    if not parts:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(parts, axis=0).astype(np.float32)


def vector_obs_tensor(obs: Dict[str, np.ndarray], key: str, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(obs[key], dtype=np.float32)).reshape(1, -1).to(device)


def single_rgb_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return (
        torch.from_numpy(np.asarray(array, dtype=np.float32))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
        / 255.0
    )


def single_depth_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., None]
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def batch_rgb_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(array, dtype=np.float32)).permute(0, 3, 1, 2).to(device) / 255.0


def batch_depth_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., None]
    return torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)


def build_actor_obs_input(
    obs: Dict[str, np.ndarray],
    policy_kind: str,
    actor_obs_key: str,
    actor_low_dim_keys: Sequence[str],
    actor_rgb_keys: Sequence[str],
    actor_depth_keys: Sequence[str],
    device: torch.device,
):
    if str(policy_kind) != "vision":
        return vector_obs_tensor(obs, actor_obs_key, device)
    payload = {}
    if actor_low_dim_keys:
        payload["low_dim"] = torch.from_numpy(concat_low_dim(obs, actor_low_dim_keys)).reshape(1, -1).to(device)
    for key in actor_rgb_keys:
        payload[key] = single_rgb_tensor(obs[key], device)
    for key in actor_depth_keys:
        payload[key] = single_depth_tensor(obs[key], device)
    return payload


def init_actor_obs_storage(
    rollout_steps: int,
    sample_obs: Dict[str, np.ndarray],
    policy_kind: str,
    actor_obs_key: str,
    actor_low_dim_keys: Sequence[str],
    actor_rgb_keys: Sequence[str],
    actor_depth_keys: Sequence[str],
):
    if str(policy_kind) != "vision":
        dim = int(np.asarray(sample_obs[actor_obs_key], dtype=np.float32).reshape(-1).shape[0])
        return np.zeros((rollout_steps, dim), dtype=np.float32)
    storage: Dict[str, np.ndarray] = {}
    if actor_low_dim_keys:
        low_dim = concat_low_dim(sample_obs, actor_low_dim_keys)
        storage["low_dim"] = np.zeros((rollout_steps, low_dim.shape[0]), dtype=np.float32)
    for key in actor_rgb_keys:
        sample = np.asarray(sample_obs[key], dtype=np.uint8)
        storage[key] = np.zeros((rollout_steps,) + tuple(sample.shape), dtype=np.uint8)
    for key in actor_depth_keys:
        sample = np.asarray(sample_obs[key], dtype=np.float32)
        storage[key] = np.zeros((rollout_steps,) + tuple(sample.shape), dtype=np.float32)
    return storage


def write_actor_obs_step(
    storage,
    step: int,
    obs: Dict[str, np.ndarray],
    policy_kind: str,
    actor_obs_key: str,
    actor_low_dim_keys: Sequence[str],
    actor_rgb_keys: Sequence[str],
    actor_depth_keys: Sequence[str],
) -> None:
    if str(policy_kind) != "vision":
        storage[step] = np.asarray(obs[actor_obs_key], dtype=np.float32).reshape(-1)
        return
    if actor_low_dim_keys:
        storage["low_dim"][step] = concat_low_dim(obs, actor_low_dim_keys)
    for key in actor_rgb_keys:
        storage[key][step] = np.asarray(obs[key], dtype=np.uint8)
    for key in actor_depth_keys:
        storage[key][step] = np.asarray(obs[key], dtype=np.float32)


def actor_storage_to_tensors(storage, policy_kind: str, device: torch.device):
    if str(policy_kind) != "vision":
        return torch.from_numpy(storage).to(device)
    payload = {}
    if "low_dim" in storage:
        payload["low_dim"] = torch.from_numpy(storage["low_dim"]).to(device)
    for key, value in storage.items():
        if key == "low_dim":
            continue
        if np.asarray(value).dtype == np.uint8:
            payload[key] = batch_rgb_tensor(value, device)
        else:
            payload[key] = batch_depth_tensor(value, device)
    return payload


def actor_batch_slice(actor_batch, indices):
    if isinstance(actor_batch, torch.Tensor):
        return actor_batch[indices]
    return {key: value[indices] for key, value in actor_batch.items()}
