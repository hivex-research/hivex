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
"""MAPPO baseline — PPO with a centralized critic.

MAPPO is identical to IPPO except the critic is centralized: each agent's value
is a function of the concatenation of every agent's observation (``centralized``
:class:`MultiAgentMLP`). It reuses the shared PPO-family loop from ``ppo.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from hivex.training.baseline.torchrl.algorithms.ppo import (
    ppo_family_evaluate,
    ppo_family_train,
)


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
    """Registry entry point for MAPPO (centralized critic)."""
    if mode == "train":
        ppo_family_train(
            make_env, config, device, run_dir, logger, seed, centralized=True,
            make_eval_env=make_eval_env,
        )
    elif mode == "test":
        ppo_family_evaluate(
            make_env, config, device, checkpoint_dir, logger, seed, centralized=True
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
