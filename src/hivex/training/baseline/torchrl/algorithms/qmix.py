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
"""QMIX baseline — value factorization with a monotonic mixing network.

Discrete-action environments only (WFC, WRM, OPC). Each agent's ``MultiDiscrete``
action is flattened to a single categorical of size ``prod(nvec)`` for the
Q-network; an inverse transform (:class:`UnflattenAction`) maps the chosen flat
action back to the per-branch vector the Unity environment expects.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, List, Optional

import torch
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.collectors import Collector
from torchrl.data import Categorical
from torchrl.data.replay_buffers import RandomSampler, ReplayBuffer
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs.transforms import Transform
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import EGreedyModule, MultiAgentMLP, QMixer, QValueModule
from torchrl.objectives import QMixerLoss, SoftUpdate

from hivex.training.baseline.torchrl import GROUP
from hivex.training.baseline.torchrl.algorithms.common import (
    action_is_continuous,
    discrete_nvec,
    group_action_spec,
    group_obs_dim,
)


class UnflattenAction(Transform):
    """Inverse transform: flat categorical action -> per-branch MultiDiscrete.

    The policy sees a single ``Discrete(prod(nvec))`` action per agent; before
    the action reaches the Unity environment it is decoded into the ``len(nvec)``
    branch indices the wrapper expects.
    """

    def __init__(self, nvec: List[int], n_agents: int, group: str = GROUP):
        self.nvec = [int(n) for n in nvec]
        self.n_agents = n_agents
        self.group = group
        super().__init__(
            in_keys=[],
            out_keys=[],
            in_keys_inv=[(group, "action")],
            out_keys_inv=[(group, "action")],
        )

    def _inv_call(self, tensordict):
        flat = tensordict.get((self.group, "action"))
        branches = []
        remainder = flat.clone()
        for base in reversed(self.nvec):
            branches.append(remainder % base)
            remainder = remainder // base
        decoded = torch.stack(list(reversed(branches)), dim=-1)
        tensordict.set((self.group, "action"), decoded)
        return tensordict

    def transform_input_spec(self, input_spec):
        n_actions = int(math.prod(self.nvec))
        device = input_spec.device
        input_spec["full_action_spec", self.group, "action"] = Categorical(
            n=n_actions, shape=(self.n_agents,), device=device
        )
        return input_spec


def _flat_action_spec(n_agents: int, n_actions: int, device: str) -> Categorical:
    return Categorical(n=n_actions, shape=(n_agents,), device=device)


def _build_modules(env, config: dict, device: str, group: str = GROUP):
    """Build the exploratory Q-network, greedy Q-network, and mixer."""
    n_agents, obs_dim = group_obs_dim(env, group)
    action_spec = group_action_spec(env, group)
    if action_is_continuous(action_spec):
        raise ValueError("QMIX supports discrete action spaces only.")
    nvec = discrete_nvec(action_spec)
    n_actions = int(math.prod(nvec))

    q_backbone = MultiAgentMLP(
        n_agent_inputs=obs_dim,
        n_agent_outputs=n_actions,
        n_agents=n_agents,
        centralized=False,
        share_params=True,
        device=device,
        depth=config["num_layers"],
        num_cells=config["num_cells"],
        activation_class=torch.nn.Tanh,
    )
    q_module = TensorDictModule(
        q_backbone,
        in_keys=[(group, "observation")],
        out_keys=[(group, "action_value")],
    )
    flat_spec = _flat_action_spec(n_agents, n_actions, device)
    value_module = QValueModule(
        action_space="categorical",
        action_value_key=(group, "action_value"),
        out_keys=[
            (group, "action"),
            (group, "action_value"),
            (group, "chosen_action_value"),
        ],
        spec=flat_spec,
        # The spec covers the whole agent group, so its shape (n_agents,) is the
        # action shape - but torchrl reads the agent dim as a batch dim and then
        # expects (n_agents, n_agents) per sample. The emitted actions are
        # correct, so disable the check rather than let it reshape them
        # (strict_shape="auto" raises outright here). Without this the default
        # becomes an error in torchrl v0.14.
        strict_shape=False,
    )
    qnet = TensorDictSequential(q_module, value_module)
    qnet_explore = TensorDictSequential(
        qnet,
        EGreedyModule(
            spec=flat_spec,
            eps_init=config["eps_init"],
            eps_end=config["eps_end"],
            annealing_num_steps=config["annealing_frames"],
            action_key=(group, "action"),
        ),
    )

    state_shape = env.observation_spec["state"].shape
    mixer = TensorDictModule(
        QMixer(
            state_shape=state_shape,
            mixing_embed_dim=config["mixer_embed_dim"],
            n_agents=n_agents,
            device=device,
        ),
        in_keys=[(group, "chosen_action_value"), "state"],
        out_keys=["chosen_action_value"],
    )
    return qnet, qnet_explore, mixer, nvec, n_agents


def _wrap_env(env, nvec: List[int], n_agents: int, group: str = GROUP):
    """Append the flat->MultiDiscrete inverse transform to the env.

    ``make_env`` already returns a ``TransformedEnv``, so append to its existing
    transform chain rather than nesting another ``TransformedEnv`` around it:
    nesting relies on auto-unwrapping, whose default torchrl is changing.
    """
    env.append_transform(UnflattenAction(nvec, n_agents, group))
    return env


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
    group: str = GROUP,
) -> None:
    """Registry entry point for QMIX."""
    torch.manual_seed(seed)
    env = make_env()
    qnet, qnet_explore, mixer, nvec, n_agents = _build_modules(env, config, device, group)
    env = _wrap_env(env, nvec, n_agents, group)

    if mode == "test":
        qnet.load_state_dict(torch.load(Path(checkpoint_dir) / "qnet.pt", map_location=device))
        returns = []
        with set_exploration_type(ExplorationType.MODE), torch.no_grad():
            for episode in range(config["eval_episodes"]):
                rollout = env.rollout(
                    max_steps=config.get("eval_max_steps", 1000),
                    policy=qnet,
                    auto_reset=True,
                    break_when_any_done=True,
                )
                episode_reward = rollout.get(("next", group, "reward")).mean(-2).sum().item()
                returns.append(episode_reward)
                if logger is not None:
                    logger({"test/episode_reward": episode_reward}, episode)
        if logger is not None and returns:
            logger(
                {"test/episode_reward_mean": sum(returns) / len(returns)},
                config["eval_episodes"],
            )
        env.close()
        return

    # --- Training ---
    collector = Collector(
        env,
        qnet_explore,
        frames_per_batch=config["frames_per_batch"],
        total_frames=config["total_frames"],
        device=device,
        # Policies here are stateless MLPs, but this matches the torchrl v0.15
        # default and silences the forward-compat warning.
        auto_register_policy_transforms=True,
    )
    buffer = ReplayBuffer(
        storage=LazyTensorStorage(config["buffer_size"], device=device),
        sampler=RandomSampler(),
        batch_size=config["batch_size"],
    )

    loss_module = QMixerLoss(qnet, mixer, delay_value=True, action_space="categorical")
    loss_module.set_keys(
        action_value=(group, "action_value"),
        local_value=(group, "chosen_action_value"),
        global_value="chosen_action_value",
        action=(group, "action"),
        reward="reward",
        done="done",
        terminated="terminated",
    )
    loss_module.make_value_estimator(gamma=config["gamma"])
    target_updater = SoftUpdate(loss_module, tau=config["tau"])
    optim = torch.optim.Adam(loss_module.parameters(), lr=config["lr"])

    frames = 0
    for data in collector:
        # QMIX optimizes a shared team return; reduce per-agent reward to a
        # single global reward matching the mixer's global value shape.
        data.set(
            ("next", "reward"),
            data.get(("next", group, "reward")).mean(-2),
        )
        buffer.extend(data.reshape(-1))

        last_loss = None
        for _ in range(config.get("utd_ratio", 1)):
            if len(buffer) < config["batch_size"]:
                break
            subdata = buffer.sample()
            loss_vals = loss_module(subdata)
            loss = loss_vals["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                loss_module.parameters(), config["max_grad_norm"]
            )
            optim.step()
            optim.zero_grad()
            target_updater.step()
            last_loss = loss

        qnet_explore[-1].step(frames=config["frames_per_batch"])
        frames += config["frames_per_batch"]
        if logger is not None and last_loss is not None:
            logger(
                {
                    "train/reward_mean": data.get(("next", "reward")).mean().item(),
                    "train/loss": last_loss.item(),
                    "train/epsilon": qnet_explore[-1].eps.item(),
                },
                frames,
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(qnet.state_dict(), run_dir / "qnet.pt")
    collector.shutdown()
