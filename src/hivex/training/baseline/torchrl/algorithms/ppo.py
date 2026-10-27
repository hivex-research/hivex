# Copyright 2022 The HIVEX Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""PPO / IPPO baseline and the shared PPO-family train/eval loop.

PPO here is *independent* PPO with parameter sharing: a per-agent policy and a
decentralized (local) critic. MAPPO and HAPPO reuse :func:`ppo_family_train`
and :func:`ppo_family_evaluate` with a centralized critic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import torch
from torchrl.collectors import Collector
from torchrl.data.replay_buffers import ReplayBuffer, SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives import ClipPPOLoss, ValueEstimators

from hivex.training.baseline.torchrl import GROUP
from hivex.training.baseline.torchrl.algorithms.common import (
    build_critic,
    build_policy,
    load_policy,
    save_policy,
)


def _build_modules(env, config: dict, device: str, centralized: bool):
    policy = build_policy(
        env,
        config,
        device,
        share_params=config.get("share_policy_params", True),
    )
    critic = build_critic(env, config, device, centralized=centralized)
    return policy, critic


def ppo_family_train(
    make_env: Callable,
    config: dict,
    device: str,
    run_dir: Path,
    logger: Optional[Callable],
    seed: int,
    centralized: bool,
) -> Path:
    """Shared on-policy PPO training loop (IPPO / MAPPO / HAPPO-critic)."""
    torch.manual_seed(seed)
    env = make_env()
    policy, critic = _build_modules(env, config, device, centralized)

    collector = Collector(
        env,
        policy,
        frames_per_batch=config["frames_per_batch"],
        total_frames=config["total_frames"],
        device=device,
        # Policies here are stateless MLPs, but this matches the torchrl v0.15
        # default and silences the forward-compat warning.
        auto_register_policy_transforms=True,
    )
    buffer = ReplayBuffer(
        storage=LazyTensorStorage(config["frames_per_batch"], device=device),
        sampler=SamplerWithoutReplacement(),
        batch_size=config["minibatch_size"],
    )

    loss_module = ClipPPOLoss(
        actor_network=policy,
        critic_network=critic,
        clip_epsilon=config["clip_epsilon"],
        entropy_coeff=config["entropy_coef"],
        critic_coeff=config["critic_coef"],
        normalize_advantage=False,
    )
    loss_module.set_keys(
        reward=(GROUP, "reward"),
        action=(GROUP, "action"),
        sample_log_prob=(GROUP, "sample_log_prob"),
        value=(GROUP, "state_value"),
        done=(GROUP, "done"),
        terminated=(GROUP, "terminated"),
    )
    loss_module.make_value_estimator(
        ValueEstimators.GAE, gamma=config["gamma"], lmbda=config["lmbda"]
    )
    gae = loss_module.value_estimator
    optim = torch.optim.Adam(loss_module.parameters(), lr=config["lr"])

    n_minibatches = max(1, config["frames_per_batch"] // config["minibatch_size"])
    frames = 0
    for data in collector:
        with torch.no_grad():
            gae(
                data,
                params=loss_module.critic_network_params,
                target_params=loss_module.target_critic_network_params,
            )
        buffer.extend(data.reshape(-1))

        last_losses = {}
        for _ in range(config["num_epochs"]):
            for _ in range(n_minibatches):
                subdata = buffer.sample()
                loss_vals = loss_module(subdata)
                loss = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    loss_module.parameters(), config["max_grad_norm"]
                )
                optim.step()
                optim.zero_grad()
                last_losses = loss_vals

        frames += config["frames_per_batch"]
        if logger is not None:
            logger(
                {
                    "train/reward_mean": data.get(("next", GROUP, "reward"))
                    .mean()
                    .item(),
                    "train/loss_objective": last_losses["loss_objective"].item(),
                    "train/loss_critic": last_losses["loss_critic"].item(),
                    "train/loss_entropy": last_losses["loss_entropy"].item(),
                },
                frames,
            )

    checkpoint = save_policy(policy, run_dir)
    collector.shutdown()  # also closes the underlying Unity environment
    return checkpoint


def ppo_family_evaluate(
    make_env: Callable,
    config: dict,
    device: str,
    checkpoint_dir: Path,
    logger: Optional[Callable],
    seed: int,
    centralized: bool,
) -> None:
    """Greedy evaluation of a trained PPO-family policy."""
    torch.manual_seed(seed)
    env = make_env()
    policy, _ = _build_modules(env, config, device, centralized)
    load_policy(policy, checkpoint_dir)

    returns = []
    agent_returns = []
    # DETERMINISTIC: argmax for discrete heads and the deterministic sample of TanhNormal for
    # continuous ones (MODE has no analytical form for TanhNormal, which hybrid environments use)
    with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
        for episode in range(config["eval_episodes"]):
            rollout = env.rollout(
                max_steps=config.get("eval_max_steps", 1000),
                policy=policy,
                auto_reset=True,
                break_when_any_done=True,
            )
            rewards = rollout.get(("next", GROUP, "reward"))
            episode_reward = rewards.sum().item()
            # rewards: (steps, n_agents, 1); per-agent return is comparable across agent counts
            agent_return = episode_reward / rewards.shape[-2]
            returns.append(episode_reward)
            agent_returns.append(agent_return)
            if logger is not None:
                logger(
                    {
                        "test/episode_reward": episode_reward,
                        "test/agent_return": agent_return,
                        "test/episode_steps": rewards.shape[0],
                    },
                    episode,
                )

    if logger is not None and returns:
        logger(
            {
                "test/episode_reward_mean": sum(returns) / len(returns),
                "test/agent_return_mean": sum(agent_returns) / len(agent_returns),
            },
            config["eval_episodes"],
        )
    env.close()


def run(
    *,
    make_env: Callable,
    config: dict,
    device: str,
    run_dir: Path,
    mode: str,
    checkpoint_dir: Optional[Path],
    logger: Optional[Callable] = None,
    seed: int = 0,
    centralized: bool = False,
) -> None:
    """Registry entry point for PPO/IPPO (decentralized critic)."""
    if mode == "train":
        ppo_family_train(
            make_env, config, device, run_dir, logger, seed, centralized
        )
    elif mode == "test":
        ppo_family_evaluate(
            make_env, config, device, checkpoint_dir, logger, seed, centralized
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
