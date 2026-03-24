import argparse
import json
import os
import random
import sys
import time
from collections import deque
from typing import Deque, Dict, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency
    SummaryWriter = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.grasp_local.domain_randomization import ObservationNoiseConfig, PhysicsRandomizationConfig
from models.grasp_local.env_local_tabletop import LocalTabletopEnv, LocalTabletopEnvConfig
from models.grasp_local.ppo_obs import (
    actor_batch_slice,
    actor_storage_to_tensors,
    build_actor_obs_input,
    init_actor_obs_storage,
    vector_obs_tensor,
    write_actor_obs_step,
)
from models.grasp_local.ppo_policy import (
    LocalGraspPPOConfig,
    LocalGraspPPOPolicy,
    LocalGraspVisionPPOConfig,
    LocalGraspVisionPPOPolicy,
    normalized_action_to_env_action,
)


def load_config(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, payload: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_runtime(train_cfg: Dict[str, object], device_name: str) -> Dict[str, object]:
    info: Dict[str, object] = {
        "device": str(device_name),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": str(torch.__version__),
    }
    matmul_precision = str(train_cfg.get("matmul_precision", "")).strip().lower()
    if matmul_precision:
        try:
            torch.set_float32_matmul_precision(matmul_precision)
            info["matmul_precision"] = matmul_precision
            if matmul_precision == "highest" and torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                info["tf32"] = False
        except Exception as exc:
            info["matmul_precision_warning"] = str(exc)
    if str(device_name).startswith("cuda") and torch.cuda.is_available():
        benchmark = bool(train_cfg.get("cuda_benchmark", True))
        try:
            torch.backends.cudnn.benchmark = benchmark
            info["cuda_benchmark"] = benchmark
        except Exception as exc:
            info["cuda_benchmark_warning"] = str(exc)
    return info


def _physics_cfg(payload: Dict[str, object]) -> PhysicsRandomizationConfig:
    payload = dict(payload or {})
    return PhysicsRandomizationConfig(**payload)


def _obs_noise_cfg(payload: Dict[str, object]) -> ObservationNoiseConfig:
    payload = dict(payload or {})
    return ObservationNoiseConfig(**payload)


def build_env_cfg(payload: Dict[str, object]) -> LocalTabletopEnvConfig:
    data = dict(payload)
    physics_payload = data.pop("physics_randomization", {})
    obs_noise_payload = data.pop("obs_noise", {})
    if "object_names" in data:
        data["object_names"] = tuple(str(v) for v in data.get("object_names", []) if str(v).strip())
    return LocalTabletopEnvConfig(
        physics_randomization=_physics_cfg(physics_payload),
        obs_noise=_obs_noise_cfg(obs_noise_payload),
        **data,
    )


def resolve_policy_kind(policy_cfg: Dict[str, object]) -> str:
    kind = str(policy_cfg.get("policy_type", "mlp")).strip().lower()
    if kind in {"vision", "ppo_vision", "ppo_tanh_gaussian_vision"}:
        return "vision"
    return "mlp"


def parse_object_override(value: str) -> Tuple[str, ...]:
    names = [part.strip() for part in str(value).split(",") if part.strip()]
    return tuple(names)


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def save_checkpoint(
    path: str,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    update: int,
    meta: Dict[str, object],
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update": int(update),
            "meta": meta,
        },
        path,
    )


@torch.no_grad()
def evaluate_policy(
    policy: torch.nn.Module,
    env_cfg: LocalTabletopEnvConfig,
    policy_kind: str,
    actor_obs_key: str,
    actor_low_dim_keys: Tuple[str, ...],
    actor_rgb_keys: Tuple[str, ...],
    actor_depth_keys: Tuple[str, ...],
    critic_obs_key: str,
    episodes: int,
    device: torch.device,
) -> Dict[str, float]:
    env = LocalTabletopEnv(env_cfg)
    success_count = 0
    hold_count = 0
    total_return = 0.0
    try:
        for _ in range(int(episodes)):
            obs, _ = env.reset()
            done = False
            ep_return = 0.0
            last_info: Dict[str, object] = {}
            while not done:
                actor_obs_t = build_actor_obs_input(
                    obs,
                    policy_kind=policy_kind,
                    actor_obs_key=actor_obs_key,
                    actor_low_dim_keys=actor_low_dim_keys,
                    actor_rgb_keys=actor_rgb_keys,
                    actor_depth_keys=actor_depth_keys,
                    device=device,
                )
                critic_obs_t = vector_obs_tensor(obs, critic_obs_key, device)
                action_t, _, _ = policy.sample_action(actor_obs_t, critic_obs_t, deterministic=True)
                env_action = normalized_action_to_env_action(action_t.squeeze(0).cpu().numpy())
                done, last_info = env.step_action(env_action)
                ep_return += float(last_info.get("reward", 0.0))
                if not done:
                    obs = env.get_observation()
            total_return += ep_return
            success_count += int(bool(last_info.get("success", False)))
            hold_count += int(str(last_info.get("state", "")) == "direct_hold")
    finally:
        env.close()
    return {
        "episodes": float(episodes),
        "success_rate": float(success_count) / max(1, int(episodes)),
        "hold_rate": float(hold_count) / max(1, int(episodes)),
        "avg_return": float(total_return) / max(1, int(episodes)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a local PPO close-lift skill without demo collection.")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default="")
    p.add_argument("--device", default="")
    p.add_argument("--object", default="", help="Single object or comma-separated object list, e.g. can,milk,bread,lemon")
    p.add_argument("--reset-phase", default="")
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--resume", default="", help="Optional checkpoint path to resume from. Updates are treated as additional updates.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    env_payload = dict(cfg["env"])
    train_cfg = dict(cfg["train"])
    policy_cfg = dict(cfg["policy"])
    policy_kind = resolve_policy_kind(policy_cfg)

    if args.object:
        object_names = parse_object_override(args.object)
        if len(object_names) == 1:
            env_payload["object_name"] = str(object_names[0])
        if object_names:
            env_payload["object_names"] = list(object_names)
    if args.reset_phase:
        env_payload["reset_phase"] = str(args.reset_phase)

    actor_obs_key = str(policy_cfg.get("actor_obs_key", "state"))
    actor_low_dim_keys = tuple(str(v) for v in policy_cfg.get("actor_low_dim_keys", []))
    actor_rgb_keys = tuple(str(v) for v in policy_cfg.get("actor_rgb_keys", []))
    actor_depth_keys = tuple(str(v) for v in policy_cfg.get("actor_depth_keys", []))
    critic_obs_key = str(policy_cfg.get("critic_obs_key", actor_obs_key))

    if policy_kind == "vision":
        env_payload["include_rgb"] = bool(actor_rgb_keys)
        env_payload["include_depth"] = bool(actor_depth_keys)
        env_payload["include_oracle_obs"] = False
    output_dir = args.output_dir or str(cfg["output_dir"])
    num_updates = int(args.updates or train_cfg.get("total_updates", 50))

    seed = int(train_cfg.get("seed", 0))
    set_seed(seed)

    device_name = args.device or str(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if str(device_name).startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] Requested device '{device_name}' but CUDA is unavailable; falling back to CPU.")
        device_name = "cpu"
    device = torch.device(device_name)
    torch.set_num_threads(max(1, int(train_cfg.get("torch_threads", 1))))
    runtime_info = configure_torch_runtime(train_cfg, device_name)

    os.makedirs(output_dir, exist_ok=True)
    resolved_config = {
        "output_dir": os.path.abspath(output_dir),
        "env": env_payload,
        "policy": policy_cfg,
        "train": train_cfg,
        "cli": {
            "config": os.path.abspath(args.config),
            "device": str(device),
            "object": str(args.object),
            "reset_phase": str(args.reset_phase),
            "updates": int(num_updates),
            "resume": os.path.abspath(args.resume) if args.resume else "",
        },
        "runtime": runtime_info,
    }
    save_json(os.path.join(output_dir, "resolved_config.json"), resolved_config)

    env_cfg = build_env_cfg(env_payload)
    env = LocalTabletopEnv(env_cfg)
    initial_obs, _ = env.reset()
    critic_obs_dim = int(np.asarray(initial_obs[critic_obs_key], dtype=np.float32).reshape(-1).shape[0])
    action_dim = int(policy_cfg.get("action_dim", 7))
    if policy_kind == "vision":
        actor_low_dim_dim = 0
        if actor_low_dim_keys:
            actor_low_dim_dim = int(
                sum(np.asarray(initial_obs[key], dtype=np.float32).reshape(-1).shape[0] for key in actor_low_dim_keys)
            )
        ppo_cfg = LocalGraspVisionPPOConfig(
            actor_low_dim_dim=actor_low_dim_dim,
            critic_obs_dim=critic_obs_dim,
            rgb_keys=actor_rgb_keys,
            depth_keys=actor_depth_keys,
            action_dim=action_dim,
            cnn_feature_dim=int(policy_cfg.get("cnn_feature_dim", 128)),
            actor_hidden_dims=tuple(int(v) for v in policy_cfg.get("actor_hidden_dims", [256, 256])),
            critic_hidden_dims=tuple(int(v) for v in policy_cfg.get("critic_hidden_dims", [256, 256])),
            activation=str(policy_cfg.get("activation", "tanh")),
            init_log_std=float(policy_cfg.get("init_log_std", -1.0)),
        )
        policy_raw = LocalGraspVisionPPOPolicy(ppo_cfg).to(device)
    else:
        actor_obs_dim = int(np.asarray(initial_obs[actor_obs_key], dtype=np.float32).reshape(-1).shape[0])
        ppo_cfg = LocalGraspPPOConfig(
            actor_obs_dim=actor_obs_dim,
            critic_obs_dim=critic_obs_dim,
            action_dim=action_dim,
            actor_hidden_dims=tuple(int(v) for v in policy_cfg.get("actor_hidden_dims", [256, 256])),
            critic_hidden_dims=tuple(int(v) for v in policy_cfg.get("critic_hidden_dims", [256, 256])),
            activation=str(policy_cfg.get("activation", "tanh")),
            init_log_std=float(policy_cfg.get("init_log_std", -1.0)),
        )
        policy_raw = LocalGraspPPOPolicy(ppo_cfg).to(device)

    policy: torch.nn.Module = policy_raw
    compile_requested = bool(train_cfg.get("compile_policy", False))
    compile_applied = False
    if compile_requested:
        if hasattr(torch, "compile"):
            try:
                policy = torch.compile(
                    policy_raw,
                    mode=str(train_cfg.get("compile_mode", "default")),
                    dynamic=bool(train_cfg.get("compile_dynamic", False)),
                )
                compile_applied = True
            except Exception as exc:
                print(json.dumps({"compile_warning": str(exc)}), flush=True)
        else:
            print(json.dumps({"compile_warning": "torch.compile unavailable in this torch build"}), flush=True)

    optimizer = torch.optim.Adam(policy_raw.parameters(), lr=float(train_cfg.get("lr", 3e-4)))

    rollout_steps = int(train_cfg.get("rollout_steps", 256))
    gamma = float(train_cfg.get("gamma", 0.995))
    gae_lambda = float(train_cfg.get("gae_lambda", 0.95))
    clip_coef = float(train_cfg.get("clip_coef", 0.2))
    vf_coef = float(train_cfg.get("vf_coef", 0.5))
    ent_coef = float(train_cfg.get("ent_coef", 0.01))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    update_epochs = int(train_cfg.get("update_epochs", 4))
    minibatch_size = int(train_cfg.get("minibatch_size", 128))
    reward_scale = float(train_cfg.get("reward_scale", 1.0))
    normalize_adv = bool(train_cfg.get("normalize_adv", True))
    eval_every = int(train_cfg.get("eval_every_updates", 5))
    eval_episodes = int(train_cfg.get("eval_episodes", 4))
    save_every = int(train_cfg.get("save_every_updates", 5))

    actor_obs_buf = init_actor_obs_storage(
        rollout_steps,
        initial_obs,
        policy_kind=policy_kind,
        actor_obs_key=actor_obs_key,
        actor_low_dim_keys=actor_low_dim_keys,
        actor_rgb_keys=actor_rgb_keys,
        actor_depth_keys=actor_depth_keys,
    )
    critic_obs_buf = np.zeros((rollout_steps, critic_obs_dim), dtype=np.float32)
    actions_buf = np.zeros((rollout_steps, action_dim), dtype=np.float32)
    logprobs_buf = np.zeros((rollout_steps,), dtype=np.float32)
    rewards_buf = np.zeros((rollout_steps,), dtype=np.float32)
    dones_buf = np.zeros((rollout_steps,), dtype=np.float32)
    values_buf = np.zeros((rollout_steps,), dtype=np.float32)

    history_path = os.path.join(output_dir, "history.jsonl")
    recent_returns: Deque[float] = deque(maxlen=20)
    recent_success: Deque[float] = deque(maxlen=20)
    recent_lengths: Deque[float] = deque(maxlen=20)
    best_eval_key = (-1.0, -1.0, -float("inf"))
    writer = None
    tensorboard_enabled = bool(train_cfg.get("tensorboard", False))
    if tensorboard_enabled:
        if SummaryWriter is None:
            print(json.dumps({"tensorboard_warning": "tensorboard is unavailable; install tensorboard to enable logs"}), flush=True)
        else:
            writer = SummaryWriter(log_dir=os.path.join(output_dir, "tb"))
            writer.add_text("config/resolved", json.dumps(resolved_config, indent=2), 0)

    meta = {
        "policy_type": "ppo_tanh_gaussian_vision" if policy_kind == "vision" else "ppo_tanh_gaussian",
        "critic_obs_key": critic_obs_key,
        "critic_obs_dim": int(critic_obs_dim),
        "action_dim": int(action_dim),
        "image_size": [int(env_cfg.obs_height), int(env_cfg.obs_width)],
        "rgb_keys": list(actor_rgb_keys),
        "depth_keys": list(actor_depth_keys),
        "object_name": str(env_cfg.object_name),
        "object_names": [str(v) for v in tuple(env_cfg.object_names or ())] if tuple(env_cfg.object_names or ()) else [str(env_cfg.object_name)],
        "reset_phase": str(env_cfg.reset_phase),
        "config_path": os.path.abspath(args.config),
        "compile_requested": bool(compile_requested),
        "compile_applied": bool(compile_applied),
        "runtime_info": runtime_info,
    }
    if policy_kind == "vision":
        meta.update(
            {
                "actor_low_dim_keys": list(actor_low_dim_keys),
                "actor_low_dim_dim": int(ppo_cfg.actor_low_dim_dim),
                "cnn_feature_dim": int(ppo_cfg.cnn_feature_dim),
                "actor_hidden_dims": [int(v) for v in ppo_cfg.actor_hidden_dims],
                "critic_hidden_dims": [int(v) for v in ppo_cfg.critic_hidden_dims],
                "activation": str(ppo_cfg.activation),
                "init_log_std": float(ppo_cfg.init_log_std),
            }
        )
    else:
        meta.update(
            {
                "actor_obs_key": actor_obs_key,
                "actor_obs_dim": int(ppo_cfg.actor_obs_dim),
                "actor_hidden_dims": [int(v) for v in ppo_cfg.actor_hidden_dims],
                "critic_hidden_dims": [int(v) for v in ppo_cfg.critic_hidden_dims],
                "activation": str(ppo_cfg.activation),
                "init_log_std": float(ppo_cfg.init_log_std),
            }
        )

    start_update = 0
    if args.resume:
        resume_path = os.path.abspath(args.resume)
        checkpoint = torch.load(resume_path, map_location=device)
        checkpoint_meta = dict(checkpoint.get("meta", {}))
        checkpoint_policy_type = str(checkpoint_meta.get("policy_type", ""))
        if checkpoint_policy_type and checkpoint_policy_type != str(meta["policy_type"]):
            raise ValueError(
                f"Checkpoint policy_type '{checkpoint_policy_type}' does not match current policy_type '{meta['policy_type']}'."
            )
        policy_raw.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_update = int(checkpoint.get("update", 0))
        meta["resumed_from"] = resume_path
        meta["resume_update"] = int(start_update)
        print(json.dumps({"resume": resume_path, "resume_update": start_update}), flush=True)

    obs = initial_obs
    ep_return = 0.0
    ep_len = 0
    next_done = 0.0

    print(
        json.dumps(
            {
                "phase": "train_start",
                "policy_kind": policy_kind,
                "device": str(device),
                "output_dir": os.path.abspath(output_dir),
                "object_names": meta.get("object_names", [meta.get("object_name", "")]),
                "reset_phase": str(env_cfg.reset_phase),
                "num_updates": int(num_updates),
                "rollout_steps": int(rollout_steps),
                "image_size": meta.get("image_size", []),
                "rgb_keys": meta.get("rgb_keys", []),
                "compile_applied": bool(compile_applied),
            }
        ),
        flush=True,
    )

    history_mode = "a" if start_update > 0 and os.path.exists(history_path) else "w"
    try:
        with open(history_path, history_mode, encoding="utf-8") as history_file:
            for update in range(start_update + 1, start_update + num_updates + 1):
                policy.eval()
                completed_episodes = 0
                update_wall_start = time.time()
                last_progress_wall = update_wall_start
                for step in range(rollout_steps):
                    write_actor_obs_step(
                        actor_obs_buf,
                        step,
                        obs,
                    policy_kind=policy_kind,
                    actor_obs_key=actor_obs_key,
                    actor_low_dim_keys=actor_low_dim_keys,
                    actor_rgb_keys=actor_rgb_keys,
                    actor_depth_keys=actor_depth_keys,
                )
                    critic_obs_buf[step] = np.asarray(obs[critic_obs_key], dtype=np.float32).reshape(-1)
                    actor_obs_t = build_actor_obs_input(
                        obs,
                        policy_kind=policy_kind,
                        actor_obs_key=actor_obs_key,
                    actor_low_dim_keys=actor_low_dim_keys,
                    actor_rgb_keys=actor_rgb_keys,
                    actor_depth_keys=actor_depth_keys,
                    device=device,
                )
                    critic_obs_t = torch.from_numpy(critic_obs_buf[step : step + 1]).to(device)
                    with torch.no_grad():
                        action_t, logprob_t, value_t = policy.sample_action(actor_obs_t, critic_obs_t, deterministic=False)
                    action_np = action_t.squeeze(0).cpu().numpy().astype(np.float32)
                    done, info = env.step_action(normalized_action_to_env_action(action_np))
                    reward = float(info.get("reward", 0.0)) * reward_scale

                    actions_buf[step] = action_np
                    logprobs_buf[step] = float(logprob_t.item())
                    values_buf[step] = float(value_t.item())
                    rewards_buf[step] = float(reward)
                    dones_buf[step] = float(done)

                    ep_return += float(reward)
                    ep_len += 1
                    if done:
                        completed_episodes += 1
                        recent_returns.append(ep_return)
                        recent_success.append(float(bool(info.get("success", False))))
                        recent_lengths.append(float(ep_len))
                        obs, _ = env.reset()
                        ep_return = 0.0
                        ep_len = 0
                        next_done = 1.0
                    else:
                        obs = env.get_observation()
                        next_done = 0.0

                    now = time.time()
                    if step == 0 or step == rollout_steps - 1 or (now - last_progress_wall) >= 15.0:
                        print(
                            json.dumps(
                                {
                                    "phase": "rollout",
                                    "update": int(update),
                                    "rollout_step": int(step + 1),
                                    "rollout_steps": int(rollout_steps),
                                    "episodes_completed": int(completed_episodes),
                                    "open_episode_len": int(ep_len),
                                    "last_reward": float(reward),
                                    "last_state": str(info.get("state", "")),
                                    "last_success": bool(info.get("success", False)),
                                    "wall_s": round(float(now - update_wall_start), 1),
                                }
                            ),
                            flush=True,
                        )
                        last_progress_wall = now

                with torch.no_grad():
                    next_value = 0.0
                    if next_done < 0.5:
                        next_critic_t = vector_obs_tensor(obs, critic_obs_key, device)
                        next_value = float(policy.value(next_critic_t).item())

                advantages = np.zeros_like(rewards_buf)
                lastgaelam = 0.0
                for t in reversed(range(rollout_steps)):
                    if t == rollout_steps - 1:
                        next_nonterminal = 1.0 - next_done
                        next_values = next_value
                    else:
                        next_nonterminal = 1.0 - dones_buf[t]
                        next_values = values_buf[t + 1]
                    delta = rewards_buf[t] + gamma * next_values * next_nonterminal - values_buf[t]
                    lastgaelam = delta + gamma * gae_lambda * next_nonterminal * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + values_buf

                b_actor_obs = actor_storage_to_tensors(actor_obs_buf, policy_kind=policy_kind, device=device)
                b_critic_obs = torch.from_numpy(critic_obs_buf).to(device)
                b_actions = torch.from_numpy(actions_buf).to(device)
                b_logprobs = torch.from_numpy(logprobs_buf).to(device)
                b_advantages = torch.from_numpy(advantages).to(device)
                b_returns = torch.from_numpy(returns).to(device)
                b_values = torch.from_numpy(values_buf).to(device)

                if normalize_adv:
                    b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

                policy.train()
                clipfracs = []
                for _epoch in range(update_epochs):
                    indices = np.random.permutation(rollout_steps)
                    for start in range(0, rollout_steps, minibatch_size):
                        mb_idx = indices[start : start + minibatch_size]
                        new_logprob, entropy, new_value = policy.evaluate_actions(
                            actor_batch_slice(b_actor_obs, mb_idx),
                            b_critic_obs[mb_idx],
                            b_actions[mb_idx],
                        )
                        logratio = new_logprob - b_logprobs[mb_idx]
                        ratio = torch.exp(logratio)
                        with torch.no_grad():
                            clipfracs.append(float(((ratio - 1.0).abs() > clip_coef).float().mean().item()))

                        pg_loss1 = -b_advantages[mb_idx] * ratio
                        pg_loss2 = -b_advantages[mb_idx] * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        value_loss = 0.5 * (new_value - b_returns[mb_idx]).pow(2).mean()
                        entropy_loss = entropy.mean()
                        loss = pg_loss + vf_coef * value_loss - ent_coef * entropy_loss

                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(policy_raw.parameters(), max_grad_norm)
                        optimizer.step()

                metrics = {
                    "update": int(update),
                    "rollout_reward_mean": float(np.mean(rewards_buf)),
                    "rollout_value_mean": float(np.mean(values_buf)),
                    "avg_episode_return_20": float(np.mean(recent_returns)) if recent_returns else 0.0,
                    "avg_episode_len_20": float(np.mean(recent_lengths)) if recent_lengths else 0.0,
                    "avg_success_20": float(np.mean(recent_success)) if recent_success else 0.0,
                    "episodes_completed": int(completed_episodes),
                    "open_episode_return": float(ep_return),
                    "open_episode_len": int(ep_len),
                    "explained_variance": explained_variance(values_buf, returns),
                    "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
                    "update_wall_s": float(time.time() - update_wall_start),
                }

                save_checkpoint(os.path.join(output_dir, "latest.pt"), policy_raw, optimizer, update, meta)
                if update % save_every == 0:
                    save_checkpoint(os.path.join(output_dir, f"update_{update:05d}.pt"), policy_raw, optimizer, update, meta)

                if eval_every > 0 and update % eval_every == 0:
                    eval_env_cfg = build_env_cfg(env_payload)
                    eval_env_cfg.runtime_verbose = False
                    eval_metrics = evaluate_policy(
                        policy,
                        eval_env_cfg,
                        policy_kind=policy_kind,
                        actor_obs_key=actor_obs_key,
                        actor_low_dim_keys=actor_low_dim_keys,
                        actor_rgb_keys=actor_rgb_keys,
                        actor_depth_keys=actor_depth_keys,
                        critic_obs_key=critic_obs_key,
                        episodes=eval_episodes,
                        device=device,
                    )
                    metrics.update({f"eval_{k}": float(v) for k, v in eval_metrics.items()})
                    eval_key = (
                        float(eval_metrics["success_rate"]),
                        float(eval_metrics["hold_rate"]),
                        float(eval_metrics["avg_return"]),
                    )
                    if eval_key > best_eval_key:
                        best_eval_key = eval_key
                        save_checkpoint(os.path.join(output_dir, "best_eval.pt"), policy_raw, optimizer, update, meta)
                        metrics["best_eval"] = True

                history_file.write(json.dumps(metrics) + "\n")
                history_file.flush()
                if writer is not None:
                    for key, value in metrics.items():
                        if isinstance(value, (int, float, bool)):
                            writer.add_scalar(key, float(value), int(update))
                    writer.flush()
                print(json.dumps(metrics), flush=True)
    finally:
        env.close()
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
