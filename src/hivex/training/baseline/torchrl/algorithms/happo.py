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
"""HAPPO baseline — Heterogeneous-Agent PPO.

HAPPO updates agents *sequentially* in a random order. Each agent's clipped PPO
objective is weighted by an accumulated importance-sampling factor ``M`` — the
product of the policy ratios of the agents already updated this step — which is
what guarantees the monotonic joint improvement. Policies are heterogeneous
(independent per-agent parameters); the critic is centralized.

Note: agents share a single Adam optimizer, so Adam's momentum couples the
per-agent updates slightly. This is a common, documented approximation of the
canonical per-agent-optimizer formulation; the sequential ratio accumulation —
HAPPO's defining feature — is implemented faithfully.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import torch
from tensordict import TensorDict
from torchrl.collectors import Collector
from torchrl.data.replay_buffers import ReplayBuffer, SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.objectives.value import GAE

from hivex.training.baseline.torchrl import GROUP
from hivex.training.baseline.torchrl.algorithms.common import (
    PeriodicEval,
    build_critic,
    build_policy,
    save_policy,
)
from torchrl.envs.utils import ExplorationType
from hivex.training.baseline.torchrl.algorithms.ppo import ppo_family_evaluate


def _agent_dist(policy, obs, group):
    """Return the joint action distribution for a batch of observations."""
    obs_td = TensorDict({(group, "observation"): obs}, batch_size=obs.shape[:1])
    return policy.get_dist(obs_td)


def _entropy(dist, action):
    try:
        return dist.entropy()
    except NotImplementedError:  # e.g. non-analytic transformed distributions
        return -dist.log_prob(action)


def _train(
    make_env: Callable,
    config: dict,
    device: str,
    run_dir: Path,
    logger: Optional[Callable],
    seed: int,
    group: str = GROUP,
    make_eval_env: Optional[Callable] = None,
) -> Path:
    torch.manual_seed(seed)
    env = make_env()
    policy = build_policy(env, config, device, share_params=False)
    critic = build_critic(env, config, device, centralized=True)
    evaluator = PeriodicEval(
        make_eval_env, policy, config, ExplorationType.DETERMINISTIC, logger, group=group,
        checkpoint=(policy, run_dir, "policy"),
    )
    evaluator.maybe(0)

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

    gae = GAE(
        gamma=config["gamma"],
        lmbda=config["lmbda"],
        value_network=critic,
        average_gae=False,
    )
    gae.set_keys(
        value=(group, "state_value"),
        reward=(group, "reward"),
        done=(group, "done"),
        terminated=(group, "terminated"),
        advantage=(group, "advantage"),
        value_target=(group, "value_target"),
    )

    actor_optim = torch.optim.Adam(policy.parameters(), lr=config["lr"])
    critic_optim = torch.optim.Adam(critic.parameters(), lr=config["lr"])

    n_agents = env.observation_spec[group, "observation"].shape[-2]
    clip = config["clip_epsilon"]
    entropy_coef = config["entropy_coef"]
    max_grad_norm = config["max_grad_norm"]
    n_minibatches = max(1, config["frames_per_batch"] // config["minibatch_size"])

    frames = 0
    skipped = 0
    for data in collector:
        with torch.no_grad():
            gae(data)
        buffer.extend(data.reshape(-1))

        last = {}
        for _ in range(config["num_epochs"]):
            for _ in range(n_minibatches):
                sub = buffer.sample()
                obs = sub.get((group, "observation"))
                action = sub.get((group, "action"))
                old_logp = sub.get((group, "sample_log_prob"))
                advantage = sub.get((group, "advantage"))
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

                # Sequential per-agent update with accumulated ratio factor M.
                factor = torch.ones(obs.shape[0], 1, device=device)
                actor_loss_val = 0.0
                for agent in torch.randperm(n_agents).tolist():
                    dist = _agent_dist(policy, obs, group)
                    new_logp = dist.log_prob(action)
                    entropy = _entropy(dist, action)

                    ratio = torch.exp(
                        new_logp[:, agent] - old_logp[:, agent]
                    ).unsqueeze(-1)
                    weighted_adv = factor * advantage[:, agent, :]
                    surr1 = ratio * weighted_adv
                    surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * weighted_adv
                    loss_agent = (
                        -torch.min(surr1, surr2).mean()
                        - entropy_coef * entropy[:, agent].mean()
                    )
                    if not torch.isfinite(loss_agent):
                        # an overflowing ratio (or factor) would write NaN into the policy;
                        # this agent's update on this minibatch is dropped and counted
                        skipped += 1
                        continue

                    actor_optim.zero_grad()
                    loss_agent.backward()
                    torch.nn.utils.clip_grad_norm_(
                        policy.parameters(), max_grad_norm
                    )
                    actor_optim.step()
                    actor_loss_val += loss_agent.item()

                    # Recompute this agent's ratio with the updated policy and
                    # fold it into the factor for the remaining agents.
                    with torch.no_grad():
                        updated_logp = _agent_dist(policy, obs, group).log_prob(
                            action
                        )
                        ratio_new = torch.exp(
                            updated_logp[:, agent] - old_logp[:, agent]
                        ).unsqueeze(-1)
                        factor = (factor * ratio_new).detach()

                # Centralized critic update.
                value = critic(
                    TensorDict(
                        {(group, "observation"): obs}, batch_size=obs.shape[:1]
                    )
                ).get((group, "state_value"))
                critic_loss = (
                    (value - sub.get((group, "value_target"))) ** 2
                ).mean()
                critic_optim.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic_optim.step()

                last = {
                    "train/actor_loss": actor_loss_val / n_agents,
                    "train/critic_loss": critic_loss.item(),
                    "train/skipped_updates": skipped,
                }

        frames += config["frames_per_batch"]
        if logger is not None and last:
            last["train/reward_mean"] = (
                data.get(("next", group, "reward")).mean().item()
            )
            logger(last, frames)
        evaluator.maybe(frames)

    checkpoint = save_policy(policy, run_dir)
    evaluator.close()
    collector.shutdown()
    return checkpoint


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
    make_eval_env: Optional[Callable] = None,
) -> None:
    """Registry entry point for HAPPO."""
    if mode == "train":
        _train(make_env, config, device, run_dir, logger, seed, make_eval_env=make_eval_env)
    elif mode == "test":
        # Heterogeneous policy (share_params=False), centralized critic.
        ppo_family_evaluate(
            make_env, config, device, checkpoint_dir, logger, seed, centralized=True
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
