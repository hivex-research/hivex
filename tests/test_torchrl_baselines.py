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
"""Smoke tests for the TorchRL MARL baselines (PPO, MAPPO, QMIX, HAPPO)."""

import os
from pathlib import Path
from sys import platform

import pytest
import torch
from torchrl.data import Bounded, Categorical, MultiCategorical, UnboundedDiscrete

from hivex.training.baseline.torchrl.algorithms import (
    available_algorithms,
    get_trainer,
)
from hivex.training.baseline.torchrl.algorithms.common import (
    MultiBranchCategorical,
    action_is_continuous,
    discrete_nvec,
)
from hivex.training.baseline.torchrl.train_test_pipeline import load_yaml

CONFIG_DIR = Path("src/hivex/training/baseline/torchrl/configs")
ALGORITHMS = ["ppo", "mappo", "qmix", "happo"]
ENVIRONMENTS = [
    "WindFarmControl",
    "WildfireResourceManagement",
    "OceanPlasticCollection",
    "DroneBasedReforestation",
    "AerialWildfireSuppression",
]

ROLLING_BALL = {
    "win32": "tests/environments/hivex_test_env_rolling_ball_headless_win/ML-Rolling-Ball_Unity.exe",
    "linux": "tests/environments/hivex_test_env_rolling_ball_headless_linux/ML-Rolling-Ball_Unity.x86_64",
}


def _rolling_ball_path():
    if platform.startswith("linux"):
        return ROLLING_BALL["linux"]
    if platform == "win32":
        return ROLLING_BALL["win32"]
    return None


def test_registry():
    assert set(available_algorithms()) == set(ALGORITHMS)
    for algo in ALGORITHMS:
        assert callable(get_trainer(algo))


@pytest.mark.parametrize("algo", ALGORITHMS)
def test_algorithm_config_loads(algo):
    cfg = load_yaml(CONFIG_DIR / "algorithms" / f"{algo}.yaml")
    assert cfg["name"] == algo


@pytest.mark.parametrize("env_name", ENVIRONMENTS)
def test_experiment_config_loads(env_name):
    cfg = load_yaml(CONFIG_DIR / "experiments" / f"{env_name}.yaml")
    assert cfg["experiment_name"] == env_name
    # the player is named directly or comes from a published release
    assert "env_path" in cfg or {"name", "version"} <= set(cfg.get("environment", {}))


def test_spec_imports_are_not_shadowed():
    """`common` must expose torchrl's real specs, not shadow them.

    torchrl's ``MultiCategorical`` *spec* shares its name with our
    multi-branch *distribution*; a same-named class in ``common`` would shadow
    the import and make ``discrete_nvec``'s isinstance checks silently fail.
    """
    from torchrl.data import Categorical as SpecCategorical
    from torchrl.data import MultiCategorical as SpecMultiCategorical

    from hivex.training.baseline.torchrl.algorithms import common

    assert common.MultiCategorical is SpecMultiCategorical
    assert common.Categorical is SpecCategorical
    assert common.MultiBranchCategorical is not SpecMultiCategorical


@pytest.mark.parametrize(
    "spec, expected",
    [
        # WindFarmControl: MultiDiscrete([3]) -> single uniform branch.
        (Categorical(n=3, shape=(8, 1)), [3]),
        # WildfireResourceManagement: MultiDiscrete([3,3,3,3]). torchrl collapses
        # uniform branches into a Categorical, so the branch count lives in the
        # shape, not in `n`.
        (Categorical(n=3, shape=(9, 4)), [3, 3, 3, 3]),
        # OceanPlasticCollection: ragged MultiDiscrete([2,3]).
        (MultiCategorical([2, 3], shape=(6, 2)), [2, 3]),
    ],
)
def test_discrete_nvec(spec, expected):
    assert discrete_nvec(spec) == expected


def test_action_is_continuous():
    assert action_is_continuous(Bounded(low=-1.0, high=1.0, shape=(3, 2)))
    assert not action_is_continuous(Categorical(n=3, shape=(3, 1)))
    # UnboundedDiscrete subclasses Unbounded, so it must not read as continuous.
    assert not action_is_continuous(UnboundedDiscrete(shape=(3,)))


def test_multi_branch_categorical():
    """Shapes and decoding of the multi-branch categorical distribution."""
    torch.manual_seed(0)
    nvec = [3, 2]
    logits = torch.randn(4, 5, sum(nvec))  # (batch, n_agents, sum(nvec))
    dist = MultiBranchCategorical(logits=logits, nvec=nvec)

    action = dist.sample()
    assert tuple(action.shape) == (4, 5, len(nvec))
    # Each branch must stay inside its own range.
    assert int(action[..., 0].max()) < nvec[0]
    assert int(action[..., 1].max()) < nvec[1]
    # log_prob / entropy aggregate across branches to one value per agent.
    assert tuple(dist.log_prob(action).shape) == (4, 5)
    assert tuple(dist.entropy().shape) == (4, 5)
    assert tuple(dist.mode.shape) == (4, 5, len(nvec))


_ENV = _rolling_ball_path()


@pytest.mark.skipif(
    _ENV is None or not os.path.exists(_ENV),
    reason="rolling-ball Unity build not available on this platform",
)
def test_ppo_smoke(tmp_path):
    """Train PPO for a handful of frames on the rolling-ball Unity env."""
    from hivex.training.baseline.torchrl.algorithms import ppo
    from hivex.training.baseline.torchrl.envs import make_env

    def make():
        return make_env(
            env_path=_ENV,
            worker_id=0,
            base_port=7005,
            no_graphics=True,
            seed=0,
            env_parameters={"agent_type": 0},
            device="cpu",
            add_state=False,
        )

    config = dict(
        num_cells=16,
        num_layers=2,
        frames_per_batch=60,
        total_frames=120,
        num_epochs=1,
        minibatch_size=30,
        clip_epsilon=0.2,
        gamma=0.99,
        lmbda=0.9,
        entropy_coef=0.001,
        critic_coef=1.0,
        lr=3e-4,
        max_grad_norm=1.0,
    )
    checkpoint = ppo.ppo_family_train(
        make, config, "cpu", tmp_path, None, seed=0, centralized=False
    )
    assert checkpoint.exists()
