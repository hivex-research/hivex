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
"""HIVEX TorchRL algorithm registry.

Maps an algorithm name to its ``run(**kwargs)`` entry point. Each trainer
accepts the same keyword contract the pipeline calls it with: ``make_env``,
``config``, ``device``, ``run_dir``, ``mode``, ``checkpoint_dir``, ``logger``,
``seed``.
"""

from typing import Callable, List

from hivex.training.baseline.torchrl.algorithms import happo, mappo, ppo, qmix

_REGISTRY = {
    "ppo": ppo.run,
    "mappo": mappo.run,
    "qmix": qmix.run,
    "happo": happo.run,
}


def get_trainer(name: str) -> Callable:
    """Return the ``run`` entry point for ``name``."""
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown algorithm '{name}'. Available: {', '.join(_REGISTRY)}."
        )
    return _REGISTRY[key]


def available_algorithms() -> List[str]:
    """List the registered algorithm names."""
    return list(_REGISTRY)
