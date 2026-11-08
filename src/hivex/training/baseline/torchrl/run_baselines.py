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
"""CLI to run HIVEX TorchRL baselines.

Examples
--------
Train + test IPPO on WindFarmControl::

    hivex-baselines --algorithm ppo --environment WindFarmControl

Run several algorithms/environments (each gets its own base port so Unity
instances never collide)::

    hivex-baselines -a ppo -a mappo -e WindFarmControl -e OceanPlasticCollection
"""

import os
import sys
import traceback
from pathlib import Path
from typing import List, Optional

import torch
import typer

from hivex.training.baseline.torchrl.algorithms import available_algorithms
from hivex.training.baseline.torchrl.train_test_pipeline import parse_shard, run_pipeline

CONFIG_DIR = Path(__file__).parent / "configs"
EXPERIMENTS_DIR = CONFIG_DIR / "experiments"
ALGORITHMS_DIR = CONFIG_DIR / "algorithms"

app = typer.Typer(add_completion=False, help="Run HIVEX TorchRL MARL baselines.")


@app.command()
def main(
    algorithm: List[str] = typer.Option(
        ...,
        "--algorithm",
        "-a",
        help=f"Algorithm(s): {', '.join(available_algorithms())}.",
    ),
    environment: List[str] = typer.Option(
        ...,
        "--environment",
        "-e",
        help="Experiment name(s), e.g. WindFarmControl (see configs/experiments).",
    ),
    device: str = typer.Option("auto", help="Torch device: auto (cuda when available), cpu or cuda."),
    base_port: int = typer.Option(5005, help="Base Unity communication port."),
    project: Optional[str] = typer.Option(
        None, help="Experiment-tracker project; omit to write only metrics.jsonl per run."
    ),
    tracker: str = typer.Option(
        "trackio",
        help="Tracker for --project: trackio (local; `uv run trackio show --project NAME`) or wandb.",
    ),
    train: bool = typer.Option(True, help="Run the training phase."),
    test: bool = typer.Option(True, help="Run the evaluation phase."),
    no_graphics: bool = typer.Option(False, help="Force -nographics. By default players run without graphics unless the experiment uses camera observations (visual_observations 1 on AerialWildfireSuppression or DroneBasedReforestation)."),
    algorithm_config: Optional[Path] = typer.Option(
        None,
        help="Override the algorithm hyperparameter YAML (default: configs/algorithms/<algorithm>.yaml).",
    ),
    total_frames: Optional[int] = typer.Option(
        None,
        help="Override total_frames per run. Use a small value for a quick smoke run.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Rerun runs that already finished (have a done.json); by default they are skipped."
    ),
    shard: Optional[str] = typer.Option(
        None, help="i/n: run every n-th run of the grid starting at the i-th (0-based), so n processes on different --base-port share one sweep (tools/sweep.py)."
    ),
    threads: int = typer.Option(
        1, help="Torch CPU threads per process. The policies are small MLPs called on a handful of observations per step; on 4 threads such a call spends its time in OpenMP spin-waits, and a learner burns three cores for the work of a third of one."
    ),
) -> None:
    """Run the train/test grid for each (algorithm, environment) pair."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(threads)
    typer.echo(f"device: {device}, torch threads: {threads}")
    port_offset = 0
    for algo in algorithm:
        if algo.lower() not in available_algorithms():
            raise typer.BadParameter(
                f"Unknown algorithm '{algo}'. Available: "
                f"{', '.join(available_algorithms())}."
            )
        for env_name in environment:
            experiment_config = EXPERIMENTS_DIR / f"{env_name}.yaml"
            if not experiment_config.exists():
                raise typer.BadParameter(
                    f"No experiment config for '{env_name}' at {experiment_config}."
                )
            algo_config = algorithm_config or ALGORITHMS_DIR / f"{algo.lower()}.yaml"
            if not algo_config.exists():
                raise typer.BadParameter(f"No algorithm config at {algo_config}.")

            typer.echo(f"=== {algo} on {env_name} (base_port={base_port + port_offset}) ===")
            run_pipeline(
                experiment_config=experiment_config,
                algorithm=algo.lower(),
                algorithm_config=algo_config,
                device=device,
                base_port=base_port + port_offset,
                no_graphics=no_graphics,
                project=project,
                tracker=tracker,
                do_train=train,
                do_test=test,
                total_frames=total_frames,
                force=force,
                shard=parse_shard(shard),
            )
            # Offset the base port per pairing so successive/parallel runs are safe.
            port_offset += 100


def cli() -> None:
    """Entry point. A failed run must end the process: the Unity gRPC server threads are not
    daemon threads, so after an uncaught exception the interpreter would wait for them at
    exit forever and the dead process would keep its machine slot (seen twice in the sweep,
    out-of-memory errors in 2026-11)."""
    try:
        app()
    except SystemExit:
        raise
    except BaseException:  # typer has usually printed the traceback; print it plainly as well
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    cli()
