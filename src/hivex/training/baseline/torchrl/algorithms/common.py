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
"""Shared building blocks for the PPO-family baselines (PPO, MAPPO, HAPPO).

Provides action-space introspection, a multi-branch categorical distribution
for ``MultiDiscrete`` Unity action spaces, and factory functions for the
per-agent policy and (optionally centralized) critic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, List, Tuple

import json

import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type
import torch.distributions as D
from tensordict.nn import TensorDictModule
from torchrl.data import (
    Bounded,
    Categorical,
    MultiCategorical,
    OneHot,
    UnboundedContinuous,
)
from torchrl.modules import (
    MultiAgentMLP,
    NormalParamExtractor,
    ProbabilisticActor,
    TanhNormal,
    ValueOperator,
)

from hivex.training.baseline.torchrl import GROUP

# NB: ``UnboundedDiscrete`` subclasses ``Unbounded``, so match the explicitly
# continuous spec rather than the shared base class.
CONTINUOUS_SPECS = (Bounded, UnboundedContinuous)
DISCRETE_SPECS = (Categorical, MultiCategorical, OneHot)

# Floor of the squashed normal's standard deviation. The log-probability of an action is
# recomputed in the loss from atanh(action), and near the tanh bounds that inversion is only
# accurate to ~3e-4 in float32: with the default floor of 1e-4 the error reaches dozens of nats
# and the importance ratios overflow (the budget probe lost six AerialWildfireSuppression and
# DroneBasedReforestation runs to NaN); at 1e-3 it stays below 0.05 nats.
SCALE_LB = 1e-3


class MultiBranchCategorical(D.Distribution):
    """Independent categoricals over the branches of a ``MultiDiscrete`` action.

    Named to avoid colliding with torchrl's ``MultiCategorical`` *spec*, which is
    imported above: a same-named class here would shadow it and silently break
    the ``isinstance`` checks in :func:`discrete_nvec`.

    ``logits`` has size ``sum(nvec)`` on its last dimension and is split into one
    categorical per branch. ``log_prob`` and ``entropy`` sum across branches so
    the returned shape matches the per-agent convention used by TorchRL losses.
    """

    arg_constraints: dict = {}
    has_enumerate_support = False

    def __init__(self, logits: torch.Tensor, nvec, validate_args=None):
        self.nvec = [int(n) for n in nvec]
        self.logits = logits
        self._cats = [
            D.Categorical(logits=chunk)
            for chunk in logits.split(self.nvec, dim=-1)
        ]
        batch_shape = logits.shape[:-1]
        super().__init__(
            batch_shape=batch_shape,
            event_shape=torch.Size([len(self.nvec)]),
            validate_args=validate_args,
        )

    def sample(self, sample_shape=torch.Size()):
        return torch.stack(
            [cat.sample(sample_shape) for cat in self._cats], dim=-1
        )

    @property
    def mode(self) -> torch.Tensor:
        return torch.stack(
            [torch.argmax(cat.logits, dim=-1) for cat in self._cats], dim=-1
        )

    @property
    def deterministic_sample(self) -> torch.Tensor:
        return self.mode

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        log_probs = [
            cat.log_prob(value[..., i]) for i, cat in enumerate(self._cats)
        ]
        return torch.stack(log_probs, dim=-1).sum(-1)

    def entropy(self) -> torch.Tensor:
        return torch.stack([cat.entropy() for cat in self._cats], dim=-1).sum(-1)


class HybridDistribution(D.Distribution):
    """A hybrid action: a squashed normal over the continuous dimensions and independent
    categoricals over the discrete branches, both in one flat vector.

    The PettingZoo wrapper exposes a hybrid Unity action space as one ``Box`` whose first
    ``continuous_dim`` entries are the continuous actions in [-1, 1] and whose remaining
    entries are the discrete branches as floats in [0, b-1], rounded on the Unity side.
    Treating the discrete entries as continuous (the first baseline did) drives their location
    into the tanh saturation whenever a branch should be chosen deterministically, where the
    log-probabilities are numerically meaningless; here they are categoricals. ``log_prob``
    and ``entropy`` sum over both parts, the categoricals' entropy analytically and the squashed
    normal's by one reparameterised sample as torchrl's losses estimate it.
    """

    arg_constraints: dict = {}
    has_rsample = False

    def __init__(self, loc, scale, logits, nvec, low, high, validate_args=None):
        self.continuous = TanhNormal(loc, scale, low=low, high=high, tanh_loc=True)
        self.discrete = MultiBranchCategorical(logits, nvec)
        self.continuous_dim = loc.shape[-1]
        super().__init__(
            batch_shape=loc.shape[:-1],
            event_shape=torch.Size([self.continuous_dim + len(self.discrete.nvec)]),
            validate_args=validate_args,
        )

    @staticmethod
    def _join(continuous: torch.Tensor, discrete: torch.Tensor) -> torch.Tensor:
        return torch.cat([continuous, discrete.to(continuous.dtype)], dim=-1)

    def sample(self, sample_shape=torch.Size()):
        return self._join(self.continuous.sample(sample_shape), self.discrete.sample(sample_shape))

    @property
    def deterministic_sample(self) -> torch.Tensor:
        return self._join(self.continuous.deterministic_sample, self.discrete.mode)

    @property
    def mode(self) -> torch.Tensor:
        return self.deterministic_sample

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        c = self.continuous_dim
        return self.continuous.log_prob(value[..., :c]) + self.discrete.log_prob(value[..., c:].round().long())

    def entropy(self) -> torch.Tensor:
        return self.discrete.entropy() - self.continuous.log_prob(self.continuous.rsample())


def hybrid_layout(spec) -> Optional[Tuple[int, List[int]]]:
    """``(continuous_dim, nvec)`` when a continuous spec is the wrapper's hybrid ``Box``
    (continuous entries bounded [-1, 1], then discrete branches bounded [0, b-1]), else ``None``."""
    if not isinstance(spec, Bounded):
        return None
    low = spec.space.low.reshape(-1, spec.shape[-1])[0]
    high = spec.space.high.reshape(-1, spec.shape[-1])[0]
    discrete = (low == 0) & (high >= 1)
    if not bool(discrete.any()):
        return None
    c = int(spec.shape[-1] - discrete.sum())
    if bool(discrete[:c].any()) or not bool(discrete[c:].all()):
        raise ValueError(f"hybrid action bounds must be continuous then discrete, got low {low.tolist()} high {high.tolist()}")
    return c, [int(h) + 1 for h in high[c:]]


class HybridParamExtractor(torch.nn.Module):
    """Split a backbone output into ``(loc, scale)`` for the continuous actions and the
    logits of the discrete branches."""

    def __init__(self, continuous_dim: int):
        super().__init__()
        self.continuous_dim = continuous_dim
        self.normal = NormalParamExtractor(scale_lb=SCALE_LB)

    def forward(self, x: torch.Tensor):
        loc, scale = self.normal(x[..., : 2 * self.continuous_dim])
        return loc, scale, x[..., 2 * self.continuous_dim :]


# --------------------------------------------------------------------- specs
def group_obs_dim(env, group: str = GROUP) -> Tuple[int, int]:
    """Return ``(n_agents, obs_dim)`` for a group's (vector) observation spec."""
    spec = env.observation_spec[group, "observation"]
    return spec.shape[-2], spec.shape[-1]


def pixel_shape(env, group: str = GROUP) -> Optional[Tuple[int, int, int]]:
    """``(C, H, W)`` of the camera observation (``envs.SplitPixels``), None without a camera."""
    group_spec = env.observation_spec[group]
    if "pixels" not in group_spec.keys():
        return None
    return tuple(int(s) for s in group_spec["pixels"].shape[-3:])


class PixelEncoder(torch.nn.Module):
    """Convolutional encoder of the per-agent camera image.

    ``(*batch, n_agents, C, H, W)`` uint8 -> ``(*batch, n_agents, out_features)``. Three strided
    3x3 convolutions and a linear layer, sized for the 32-42 pixel HIVEX cameras. One network for
    every agent when ``share_params`` (like the MLP behind it), one per agent otherwise (HAPPO).
    """

    def __init__(self, in_shape: Tuple[int, int, int], n_agents: int, out_features: int = 64,
                 share_params: bool = True, device=None):
        super().__init__()
        self.n_agents = n_agents
        self.share_params = share_params
        self.out_features = out_features
        self.nets = torch.nn.ModuleList(
            [self._make(in_shape, out_features) for _ in range(1 if share_params else n_agents)]
        ).to(device)

    @staticmethod
    def _make(in_shape, out_features):
        channels, height, width = in_shape
        conv = torch.nn.Sequential(
            torch.nn.Conv2d(channels, 16, 3, stride=2), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, stride=2), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 32, 3, stride=2), torch.nn.ReLU(),
            torch.nn.Flatten(),
        )
        with torch.no_grad():
            flat = conv(torch.zeros(1, channels, height, width)).shape[-1]
        return torch.nn.Sequential(conv, torch.nn.Linear(flat, out_features), torch.nn.ReLU())

    # Frames per chunk when no gradient is needed (the value pass over a whole collector batch,
    # the rollouts). The first convolution's activations of a 6000-frame AerialWildfireSuppression
    # batch are 0.5 GB and the float copy of the images 0.4 GB; on Windows the process never gives
    # such blocks back, and twenty learners share one machine (see README, memory).
    NO_GRAD_CHUNK = 512

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        batch = pixels.shape[:-4]
        x = pixels.reshape(-1, *pixels.shape[-4:])  # (B, n_agents, C, H, W) uint8
        if not torch.is_grad_enabled() and x.shape[0] > self.NO_GRAD_CHUNK:
            features = torch.cat([self._encode(chunk) for chunk in x.split(self.NO_GRAD_CHUNK)])
        else:
            features = self._encode(x)
        return features.reshape(*batch, self.n_agents, self.out_features)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        if self.share_params:
            return self.nets[0](x.flatten(0, 1)).unflatten(0, (x.shape[0], self.n_agents))
        return torch.stack([net(x[:, i]) for i, net in enumerate(self.nets)], dim=1)


class EncodedBackbone(torch.nn.Module):
    """Image features (``PixelEncoder``) concatenated with the vector observation, then the
    multi-agent MLP and an optional head (the distribution-parameter extractor)."""

    def __init__(self, encoder: PixelEncoder, mlp: torch.nn.Module, head: Optional[torch.nn.Module] = None):
        super().__init__()
        self.encoder = encoder
        self.mlp = mlp
        self.head = head if head is not None else torch.nn.Identity()

    def forward(self, pixels: torch.Tensor, observation: torch.Tensor) -> torch.Tensor:
        return self.head(self.mlp(torch.cat([self.encoder(pixels), observation], dim=-1)))


def build_backbone(env, config: dict, device: str, group: str, n_outputs: int, *,
                   share_params: bool, centralized: bool = False, head=None):
    """The network in front of the distribution or value head and its observation keys.

    Without a camera: the ``MultiAgentMLP`` on ``(group, "observation")`` (``head`` appended in
    a ``Sequential``). With one: the MLP reads the vector observation plus ``pixel_features``
    (config, default 64) encoder features of ``(group, "pixels")``.
    """
    n_agents, obs_dim = group_obs_dim(env, group)
    shape = pixel_shape(env, group)
    features = int(config.get("pixel_features", 64)) if shape else 0
    mlp = MultiAgentMLP(
        n_agent_inputs=obs_dim + features,
        n_agent_outputs=n_outputs,
        n_agents=n_agents,
        centralized=centralized,
        share_params=share_params,
        device=device,
        depth=config["num_layers"],
        num_cells=config["num_cells"],
        activation_class=torch.nn.Tanh,
    )
    if shape is None:
        net = mlp if head is None else torch.nn.Sequential(mlp, head)
        return net, [(group, "observation")]
    encoder = PixelEncoder(shape, n_agents, features, share_params=share_params, device=device)
    return EncodedBackbone(encoder, mlp, head), [(group, "pixels"), (group, "observation")]


def group_action_spec(env, group: str = GROUP):
    return env.full_action_spec[group, "action"]


def action_is_continuous(spec) -> bool:
    return isinstance(spec, CONTINUOUS_SPECS)


def discrete_nvec(spec) -> List[int]:
    """Branch sizes for a discrete action spec.

    A group action spec has shape ``(n_agents, n_branches)``. TorchRL represents
    *ragged* branches as a ``MultiCategorical`` carrying an explicit
    ``nvec`` (replicated across the agent dimension), but collapses *uniform*
    branches into a ``Categorical`` whose last dimension is the branch
    count and whose ``n`` is the shared branch size — so the branch count must be
    recovered from the shape, not from ``n``.
    """
    # The MultiCategorical spec subclasses Categorical, so it must match first.
    if isinstance(spec, MultiCategorical):
        nvec = spec.nvec
        while getattr(nvec, "ndim", 0) > 1:
            nvec = nvec[0]
        return [int(n) for n in nvec]
    if isinstance(spec, OneHot):
        # Last dimension is the one-hot size, i.e. a single branch.
        return [int(spec.space.n)]
    if isinstance(spec, Categorical):
        n_branches = spec.shape[-1] if len(spec.shape) > 1 else 1
        return [int(spec.space.n)] * int(n_branches)
    raise TypeError(f"Unsupported discrete action spec: {type(spec)}")


# ------------------------------------------------------------------ modules
def build_policy(
    env,
    config: dict,
    device: str,
    group: str = GROUP,
    share_params: bool = True,
) -> ProbabilisticActor:
    """Build a shared-parameter per-agent stochastic policy.

    Continuous action spaces use a ``TanhNormal`` (``tanh_loc``: the location is bounded to
    +-5 before the squashing, so an action cannot be pushed into the saturation where its
    log-probability is lost to float32); hybrid ones :class:`HybridDistribution`; discrete
    (``MultiDiscrete``) spaces :class:`MultiBranchCategorical`.
    """
    action_spec = group_action_spec(env, group)

    if action_is_continuous(action_spec):
        action_dim = action_spec.shape[-1]
        layout = hybrid_layout(action_spec)
        if layout is None:
            n_outputs, extractor = 2 * action_dim, NormalParamExtractor(scale_lb=SCALE_LB)
            out_keys = [(group, "loc"), (group, "scale")]
            in_keys = {"loc": (group, "loc"), "scale": (group, "scale")}
            distribution_class = TanhNormal
            distribution_kwargs = {"low": action_spec.space.low, "high": action_spec.space.high, "tanh_loc": True}
        else:
            c, nvec = layout
            n_outputs, extractor = 2 * c + sum(nvec), HybridParamExtractor(c)
            out_keys = [(group, "loc"), (group, "scale"), (group, "logits")]
            in_keys = {"loc": (group, "loc"), "scale": (group, "scale"), "logits": (group, "logits")}
            distribution_class = HybridDistribution
            distribution_kwargs = {
                "nvec": nvec,
                "low": action_spec.space.low[..., :c],
                "high": action_spec.space.high[..., :c],
            }
        net, obs_keys = build_backbone(
            env, config, device, group, n_outputs, share_params=share_params, head=extractor
        )
        module = TensorDictModule(net, in_keys=obs_keys, out_keys=out_keys)
        return ProbabilisticActor(
            module=module,
            spec=env.full_action_spec[group, "action"],
            in_keys=in_keys,
            out_keys=[(group, "action")],
            distribution_class=distribution_class,
            distribution_kwargs=distribution_kwargs,
            return_log_prob=True,
            log_prob_key=(group, "sample_log_prob"),
        )

    # Discrete (MultiDiscrete) action space.
    nvec = discrete_nvec(action_spec)
    net, obs_keys = build_backbone(env, config, device, group, sum(nvec), share_params=share_params)
    module = TensorDictModule(net, in_keys=obs_keys, out_keys=[(group, "logits")])
    return ProbabilisticActor(
        module=module,
        spec=env.full_action_spec[group, "action"],
        in_keys={"logits": (group, "logits")},
        out_keys=[(group, "action")],
        distribution_class=MultiBranchCategorical,
        distribution_kwargs={"nvec": nvec},
        return_log_prob=True,
        log_prob_key=(group, "sample_log_prob"),
    )


def build_critic(
    env,
    config: dict,
    device: str,
    group: str = GROUP,
    centralized: bool = False,
) -> ValueOperator:
    """Build a per-agent value network.

    ``centralized=True`` (MAPPO/HAPPO) makes each agent's value a function of the
    concatenation of every agent's observation; ``False`` (IPPO) keeps it local.
    """
    critic_net, obs_keys = build_backbone(
        env, config, device, group, 1, share_params=True, centralized=centralized
    )
    return ValueOperator(
        module=critic_net,
        in_keys=obs_keys,
        out_keys=[(group, "state_value")],
    )


# --------------------------------------------------------------- checkpoints
def save_policy(policy: torch.nn.Module, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "policy.pt"
    torch.save(policy.state_dict(), path)
    return path


def checkpoint_path(checkpoint_dir: Path, name: str, which: str) -> Path:
    """``<name>_best.pt`` (the checkpoint with the best periodic-eval return) when
    ``which`` is ``best`` and it exists, else ``<name>.pt`` (the final one)."""
    checkpoint_dir = Path(checkpoint_dir)
    if which not in ("best", "final"):
        raise ValueError(f"test_checkpoint must be 'best' or 'final', got {which!r}")
    best = checkpoint_dir / f"{name}_best.pt"
    if which == "best" and best.exists():
        return best
    return checkpoint_dir / f"{name}.pt"


def load_policy(policy: torch.nn.Module, checkpoint_dir: Path, which: str = "best") -> Path:
    path = checkpoint_path(checkpoint_dir, "policy", which)
    policy.load_state_dict(torch.load(path, map_location="cpu"))
    return path


# --------------------------------------------------------------- evaluation
def rollout_returns(env, policy, config: dict, exploration, group: str = GROUP):
    """``eval_episodes`` episodes of ``policy`` on ``env`` without exploration.

    Returns three lists: team return (sum over agents and steps), per-agent return
    (team return / agent count, comparable across agent counts) and episode length.
    """
    returns, agent_returns, steps = [], [], []
    with set_exploration_type(exploration), torch.no_grad():
        for _ in range(config["eval_episodes"]):
            rollout = env.rollout(
                max_steps=config.get("eval_max_steps", 1000),
                policy=policy,
                auto_reset=True,
                break_when_any_done=True,
            )
            rewards = rollout.get(("next", group, "reward"))
            episode_reward = rewards.sum().item()
            returns.append(episode_reward)
            agent_returns.append(episode_reward / rewards.shape[-2])
            steps.append(rewards.shape[0])
    return returns, agent_returns, steps


def log_test_episodes(logger, returns, agent_returns, steps) -> None:
    """The test phase's log lines: one per episode, then the means."""
    if logger is None:
        return
    for episode, (r, a, n) in enumerate(zip(returns, agent_returns, steps)):
        logger({"test/episode_reward": r, "test/agent_return": a, "test/episode_steps": n}, episode)
    if returns:
        logger(
            {
                "test/episode_reward_mean": sum(returns) / len(returns),
                "test/agent_return_mean": sum(agent_returns) / len(agent_returns),
            },
            len(returns),
        )


class PeriodicEval:
    """Greedy evaluation every ``eval_interval`` frames during training (and at frame 0).

    Runs on its own environment (``make_eval_env``, a second player on its own port) so
    the collector's episodes are untouched. Logs the episode returns as lists under
    ``eval/``: the learning curves the marl-eval export is built from. Disabled when
    ``eval_interval`` is 0 or no evaluation environment or logger is given.

    With ``checkpoint=(module, run_dir, name)`` the evaluation with the best mean return
    also saves ``module``'s state to ``run_dir/<name>_best.pt`` and records it in
    ``run_dir/best.json``: a policy can collapse after its best point (OPC PPO fell from
    1017 to 637, AWS PPO from 33 to -305 within the 1M-frame budget probe), and the test
    phase evaluates this checkpoint unless ``test_checkpoint: final`` is configured.
    """

    def __init__(self, make_eval_env: Optional[Callable], policy, config: dict, exploration,
                 logger: Optional[Callable], wrap: Optional[Callable] = None, group: str = GROUP,
                 checkpoint: Optional[tuple] = None):
        self.interval = int(config.get("eval_interval", 0) or 0)
        self.enabled = self.interval > 0 and make_eval_env is not None and logger is not None
        self.make_eval_env, self.policy, self.config = make_eval_env, policy, config
        self.exploration, self.logger, self.wrap, self.group = exploration, logger, wrap, group
        self.checkpoint = checkpoint
        self.best: Optional[dict] = None
        self.env = None
        self.next_at = 0

    def maybe(self, frames: int) -> None:
        if not self.enabled or frames < self.next_at:
            return
        while self.next_at <= frames:
            self.next_at += self.interval
        if self.env is None:
            self.env = self.make_eval_env()
            if self.wrap is not None:
                self.env = self.wrap(self.env)
        returns, agent_returns, steps = rollout_returns(
            self.env, self.policy, self.config, self.exploration, self.group
        )
        return_mean = sum(returns) / len(returns)
        self.logger(
            {
                "eval/returns": returns,
                "eval/agent_returns": agent_returns,
                "eval/episode_steps": steps,
                "eval/return_mean": return_mean,
                "eval/agent_return_mean": sum(agent_returns) / len(agent_returns),
            },
            frames,
        )
        if self.checkpoint is not None and (self.best is None or return_mean > self.best["eval/return_mean"]):
            module, run_dir, name = self.checkpoint
            run_dir = Path(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save(module.state_dict(), run_dir / f"{name}_best.pt")
            self.best = {"frames": frames, "eval/return_mean": return_mean, "checkpoint": f"{name}_best.pt"}
            (run_dir / "best.json").write_text(json.dumps(self.best, indent=1), encoding="utf-8")

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
