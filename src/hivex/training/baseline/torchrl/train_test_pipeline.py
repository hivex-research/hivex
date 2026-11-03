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
"""Generic TorchRL train/test pipeline for HIVEX baselines.

Iterates the task/difficulty/run grid declared in an experiment YAML, sets the
matching Unity environment parameters, and delegates the actual optimization to
an algorithm ``run`` function looked up in the algorithm registry. Handling of
ports (for concurrent Unity instances) and Weights & Biases logging lives here
so every algorithm shares it.
"""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import yaml
from tqdm import tqdm

from hivex.environments import needs_graphics, resolve_env_path as resolve_environment
from hivex.training.baseline.torchrl.envs import make_env

REPO_ROOT = Path(__file__).resolve().parents[5]
"""Repository root (…/src/hivex/training/baseline/torchrl/ -> repo)."""


def load_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def iter_grid(grid: Optional[Dict[str, List]]) -> Iterator[Dict[str, float]]:
    """Yield every combination of the grid parameters as a dict.

    ``{"task": [0, 1], "pattern": [0, 1]}`` yields ``{"task": 0, "pattern": 0}``,
    ``{"task": 0, "pattern": 1}``, … Keys with scalar values are held constant.
    """
    if not grid:
        yield {}
        return
    keys = list(grid.keys())
    value_lists = [v if isinstance(v, list) else [v] for v in grid.values()]
    for combination in itertools.product(*value_lists):
        yield dict(zip(keys, combination))


def run_name(experiment_name: str, params: Dict[str, float], run_id: int, mode: str) -> str:
    """Build a deterministic run name, e.g. ``WFC_pattern_3_task_1_run_id_0_train``."""
    suffix = "".join(
        f"_{key}_{str(value).replace('.', '')}" for key, value in params.items()
    )
    return f"{experiment_name}{suffix}_run_id_{run_id}_{mode}"


DONE_FILE = "done.json"


def clear_partial(run_dir: Path) -> None:
    """Remove what a killed run left behind: it restarts from scratch, and the logger would
    otherwise append the new curve to the old partial metrics.jsonl."""
    if run_dir.exists() and not (run_dir / DONE_FILE).exists():
        shutil.rmtree(run_dir)


def resolve_budget(spec, algorithm: str, task=None) -> Optional[int]:
    """The ``total_frames`` an experiment config sets for one run.

    ``spec`` is the experiment's ``total_frames``: an int for every run, or a mapping with
    any of ``default``, ``<algorithm>: int`` and ``tasks: {<task>: int | {default, <algorithm>}}``.
    The most specific entry wins: the task's algorithm entry, the task's default, the
    algorithm's entry, the default. ``None`` when nothing applies (the algorithm config's
    value stands). The budgets come from the probe curves: ``tools/budget_probe.py budgets``.
    """
    if spec is None:
        return None
    if not isinstance(spec, dict):
        return int(spec)
    per_task = spec.get("tasks", {}).get(task) if task is not None else None
    for level in (per_task, spec):
        if level is None:
            continue
        if not isinstance(level, dict):
            return int(level)
        if algorithm in level:
            return int(level[algorithm])
        if "default" in level:
            return int(level["default"])
    return None

WORKER_IDS = 100
"""Worker ids (ports above ``base_port``) one pipeline process cycles through. A run takes
two (its training and its evaluation player); the ids wrap after 50 runs, when the players
that last used them have been closed for hours, so a process never leaves its port block."""


def parse_shard(shard: Optional[str]) -> Optional[Tuple[int, int]]:
    """``"2/5"`` -> ``(2, 5)``: shard 2 of 5 (0-based); ``None`` -> ``None``."""
    if not shard:
        return None
    index, count = (int(x) for x in shard.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"shard must be i/n with 0 <= i < n, got {shard!r}")
    return index, count


def is_done(run_dir: Path) -> bool:
    """True when the run in ``run_dir`` finished (its ``done.json`` exists)."""
    return (Path(run_dir) / DONE_FILE).exists()


def mark_done(run_dir: Path, info: dict) -> None:
    """Write the completion marker that lets the next invocation skip this run."""
    import json
    from datetime import datetime, timezone

    payload = {**info, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (Path(run_dir) / DONE_FILE).write_text(json.dumps(payload, indent=2, default=str))


def resolve_env_path(exp: dict) -> str:
    """The player for an experiment: its ``env_path`` (relative to the repo root if needed),
    or the published ``environment: {name, version}`` fetched by :mod:`hivex.environments`."""
    return resolve_environment(exp, root=REPO_ROOT)


def make_logger(
    project: Optional[str],
    name: str,
    config: dict,
    run_dir: Optional[Path] = None,
    tracker: str = "trackio",
    group: Optional[str] = None,
) -> Optional[Callable]:
    """Return a ``log(metrics: dict, step: int)`` callback.

    Always appends to ``run_dir/metrics.jsonl`` when ``run_dir`` is given. With a
    ``project`` the metrics also go to an experiment tracker: ``trackio`` (local, no
    account; ``uv run trackio show --project NAME`` opens the dashboard) or ``wandb``.
    ``group`` gathers the runs of one algorithm/experiment pair in the dashboard.
    Returns ``None`` only when neither applies.
    """
    import json

    sinks = []
    finishers = []
    if run_dir is not None:
        path = Path(run_dir) / "metrics.jsonl"
        path.write_text("")

        def _to_file(metrics: dict, step: int) -> None:
            with open(path, "a") as f:
                f.write(json.dumps({"step": step, **metrics}) + "\n")

        sinks.append(_to_file)
    if project is not None:
        if tracker == "trackio":
            import trackio

            run = trackio.init(project=project, name=name, group=group, config=config)
        elif tracker == "wandb":
            import wandb

            run = wandb.init(project=project, name=name, group=group, config=config, reinit=True)
        else:
            raise ValueError(f"Unknown tracker {tracker!r}: trackio or wandb.")
        sinks.append(lambda metrics, step: run.log(metrics, step=step))
        finishers.append(run.finish)
    if not sinks:
        return None

    def _log(metrics: dict, step: int) -> None:
        for sink in sinks:
            sink(metrics, step)

    _log.finish = lambda: [finish() for finish in finishers]  # type: ignore[attr-defined]
    return _log


def run_pipeline(
    experiment_config: Path,
    algorithm: str,
    algorithm_config: Optional[Path] = None,
    results_root: Path = REPO_ROOT / "results_torchrl",
    device: str = "cpu",
    base_port: int = 5005,
    no_graphics: bool = False,  # force -nographics; otherwise derived from the experiment
    project: Optional[str] = None,
    tracker: str = "trackio",
    do_train: bool = True,
    do_test: bool = True,
    total_frames: Optional[int] = None,
    force: bool = False,
    shard: Optional[Tuple[int, int]] = None,
) -> None:
    """Run the full train/test grid for one algorithm on one environment.

    Every finished run leaves a ``done.json`` in its folder and is skipped on the next
    invocation, so a crashed or interrupted sweep continues where it stopped; ``force``
    reruns everything.

    Args:
        shard: ``(i, n)`` takes every n-th run of the grid starting at the i-th, so n
            processes (each on its own ``base_port``) share one sweep; the test phase of a
            shard evaluates the runs the same shard trained. ``None`` runs the whole grid.
        total_frames: Overrides the ``total_frames`` of the experiment and algorithm
            configs. Useful for a short smoke run before committing to a full sweep.
        force: Rerun runs that already have a ``done.json``.
        project: Experiment-tracker project (see :func:`make_logger`); ``None`` writes
            only ``metrics.jsonl``.
        tracker: ``trackio`` or ``wandb``.
    """
    from hivex.training.baseline.torchrl.algorithms import get_trainer

    trainer = get_trainer(algorithm)
    exp = load_yaml(experiment_config)

    if algorithm_config is None:
        algorithm_config = (
            Path(__file__).parent / "configs" / "algorithms" / f"{algorithm}.yaml"
        )
    algo_cfg = load_yaml(algorithm_config)
    # the training budget is a property of the environment, task and algorithm, read off the
    # probe curves (tools/budget_probe.py budgets): the experiment's `total_frames` replaces the
    # algorithm config's per run (see resolve_budget); --total-frames replaces both
    budget_spec = exp.get("total_frames")

    def run_config(params: Dict[str, float]) -> dict:
        cfg = dict(algo_cfg)
        budget = resolve_budget(budget_spec, algorithm, params.get("task"))
        if budget is not None:
            cfg["total_frames"] = budget
        if total_frames is not None:
            cfg["total_frames"] = total_frames
        return cfg
    # episode length is an environment property: evaluate whole episodes
    if "eval_max_steps" in exp:
        algo_cfg["eval_max_steps"] = exp["eval_max_steps"]

    experiment_name = exp["experiment_name"]
    env_path = resolve_env_path(exp)
    grid = exp.get("environment_parameters", {})
    # -nographics unless the agents observe through cameras: a rendering player grows with
    # every frame it draws (see hivex.environments.needs_graphics); `no_graphics` in the
    # experiment config overrides the rule either way
    if not no_graphics:
        no_graphics = bool(exp.get("no_graphics", not needs_graphics(env_path, grid)))
    train_run_count = exp.get("train_run_count", 1)
    test_run_count = exp.get("test_run_count", 1)
    seed = exp.get("seed", 5000)

    # Each (permutation, run) pair gets two worker ids (the training player and the
    # evaluation player of PeriodicEval) so concurrent Unity instances never share a port.
    worker_id = 0

    algo_results = results_root / algorithm / experiment_name
    permutations = list(iter_grid(grid))
    tracker_group = f"{algorithm}:{experiment_name}"

    def runs(run_count):
        # run_id outermost: the first seed of every permutation finishes before the second
        # starts, so a partial sweep still covers the grid
        items = [(run_id, params) for run_id in range(run_count) for params in permutations]
        if shard is not None:
            items = items[shard[0]::shard[1]]
        return items

    def logger_for(name, params, run_dir, cfg):
        config = {"algorithm": algorithm, "experiment": experiment_name, **cfg, **params}
        # the tracker run name carries the algorithm: the results folder does, the run name alone
        # would be the same for ppo and mappo on one task
        return make_logger(project, f"{algorithm}_{name}", config, run_dir, tracker=tracker, group=tracker_group)

    if do_train:
        for run_id, params in tqdm(runs(train_run_count), desc=f"{algorithm}:{experiment_name}:train"):
            name = run_name(experiment_name, params, run_id, "train")
            run_dir = algo_results / "train" / name
            if is_done(run_dir) and not force:
                continue
            clear_partial(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)

            current_worker = worker_id
            worker_id = (worker_id + 2) % WORKER_IDS

            def env_fn(current_worker=current_worker, params=params, offset=0, seed_offset=0):
                return make_env(
                    env_path=env_path,
                    worker_id=current_worker + offset,
                    base_port=base_port,
                    no_graphics=no_graphics,
                    seed=seed + run_id + seed_offset,
                    env_parameters=params,
                    device=device,
                    add_state=algo_cfg.get("requires_state", False),
                )

            run_cfg = run_config(params)
            logger = logger_for(name, params, run_dir, run_cfg)
            trainer(
                make_env=env_fn,
                config=run_cfg,
                device=device,
                run_dir=run_dir,
                mode="train",
                checkpoint_dir=None,
                logger=logger,
                seed=seed + run_id,
                # the evaluation player: its own port, its own seed (neither the
                # training nor the test seed)
                make_eval_env=lambda env_fn=env_fn: env_fn(offset=1, seed_offset=500),
            )
            if logger is not None:
                logger.finish()
            mark_done(run_dir, {"mode": "train", "params": params, "run_id": run_id,
                                "seed": seed + run_id, "total_frames": run_cfg["total_frames"]})

    if do_test:
        for run_id, params in tqdm(runs(test_run_count), desc=f"{algorithm}:{experiment_name}:test"):
            train_dir = algo_results / "train" / run_name(
                experiment_name, params, run_id, "train"
            )
            name = run_name(experiment_name, params, run_id, "test")
            run_dir = algo_results / "test" / name
            if is_done(run_dir) and not force:
                continue
            if not is_done(train_dir):
                print(f"[hivex] {name}: no finished training run at {train_dir}, skipped")
                continue
            clear_partial(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)

            current_worker = worker_id
            worker_id = (worker_id + 2) % WORKER_IDS

            def env_fn(current_worker=current_worker, params=params):
                return make_env(
                    env_path=env_path,
                    worker_id=current_worker,
                    base_port=base_port,
                    no_graphics=no_graphics,
                    seed=seed + 1000 + run_id,
                    env_parameters=params,
                    device=device,
                    add_state=algo_cfg.get("requires_state", False),
                )

            run_cfg = run_config(params)
            logger = logger_for(name, params, run_dir, run_cfg)
            trainer(
                make_env=env_fn,
                config=run_cfg,
                device=device,
                run_dir=run_dir,
                mode="test",
                checkpoint_dir=train_dir,
                logger=logger,
                seed=seed + 1000 + run_id,
            )
            if logger is not None:
                logger.finish()
            mark_done(run_dir, {"mode": "test", "params": params, "run_id": run_id,
                                "seed": seed + 1000 + run_id, "checkpoint": str(train_dir)})
