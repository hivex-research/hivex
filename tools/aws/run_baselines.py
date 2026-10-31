"""Parallel, resumable Aerial Wildfire Suppression baseline runner.

Mirrors hivex's ml_agents train_test_pipeline (same run names and results layout under
D:/dev/hivex/results) but gives every run its own seed, uses several envs per run, caps the
test length and runs several jobs at once. Each job trains, then tests the trained policy
with the learning rate set to 0 on a different seed. Re-running skips finished runs and
resumes interrupted training.

usage: run_baselines.py [parallel] [smoke|main|ablation|agent_count|heldout|episode_length]
"""
import copy
import queue
import subprocess
import sys
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import yaml

HIVEX = Path("D:/dev/hivex")
ML = HIVEX / "src/hivex/training/baseline/ml_agents"
BASE_CONFIG = ML / "configs/mlagents/AerialWildfireSuppression_hivex.yaml"
ENV_PATH = ML / "dev_environments/Hivex_AerialWildfireSuppression_win/Hivex_AerialWildfireSuppression.exe"
LEARN = "C:/Users/pdsie/anaconda3/envs/hivex-research-mlagents/Scripts/mlagents-learn.exe"
OUT = HIVEX / "results" / "_aws_driver"  # generated configs, per-run logs, driver.log
CONFIGS = OUT / "configs"
LOGS = OUT / "logs"

PARALLEL = int(sys.argv[1]) if len(sys.argv) > 1 else 3
JOB_SET = sys.argv[2] if len(sys.argv) > 2 else "main"
NUM_ENVS = 4
TEST_MAX_STEPS = 18000  # 10 episodes x 3 planes x 600 decisions (3000-step episodes)
EPISODE_LENGTH = 3000   # the player's default; the episode_length set tries 2000
LEVELS = range(1, 6)    # terrain elevation 1-5 (players before 2026-10-31 had 1-10)
# training budget in decisions: the fire tasks 1M (a decision every 5 steps, 5M env steps),
# the sub-tasks 5-8 (solved within a few hundred steps) 200k
TRAIN_MAX_STEPS = {0: 2000000, 1: 1000000, 2: 1000000, 3: 1000000, 4: 1000000, 5: 200000, 6: 200000, 7: 200000, 8: 200000}
RUNS = 3
EXPERIMENT = "AerialWildfireSuppression"

# each running job owns one block of 20 ports (train: +0..3, test: +10..13)
SLOTS = queue.Queue()
for _slot in range(PARALLEL):
    SLOTS.put(7200 + 20 * _slot)


def smoke_jobs():
    # the hardest default setting and a middle one, one seed
    for level in (5, 3):
        yield (EXPERIMENT + "_smoke_v4_wasteddrop", f"terrain_elevation_{level}_task_0", 0, {"terrain_elevation": level, "task": 0})


def check_jobs():
    # reward validation runs from the 1-10 elevation players (before 2026-10-31); level 10 now clamps to 5
    # reward validation before the grid: 1M decisions each
    yield (EXPERIMENT + "_check", "terrain_elevation_10_task_0_own_scale_10", 0, {"terrain_elevation": 10, "task": 0, "own_scale": 10})
    yield (EXPERIMENT + "_check", "terrain_elevation_10_task_0_own_scale_20", 0, {"terrain_elevation": 10, "task": 0, "own_scale": 20})
    yield (EXPERIMENT + "_check", "terrain_elevation_5_task_3", 0, {"terrain_elevation": 5, "task": 3})
    yield (EXPERIMENT + "_check", "terrain_elevation_5_task_2", 0, {"terrain_elevation": 5, "task": 2})
    yield (EXPERIMENT + "_check", "terrain_elevation_3_task_4", 0, {"terrain_elevation": 3, "task": 4})
    yield (EXPERIMENT + "_check", "terrain_elevation_5_task_1", 0, {"terrain_elevation": 5, "task": 1})


def check2_jobs():
    # own term alternatives at 1M decisions: flat bonus per drop on fire (own_scale 0) against the
    # per-tree own term (own_scale 50, run 4); task 3 with the own term; task 2 at own_scale 50
    yield (EXPERIMENT + "_check2", "terrain_elevation_10_task_0_hit_bonus_8", 0, {"terrain_elevation": 10, "task": 0, "own_scale": 0, "hit_bonus": 8})
    yield (EXPERIMENT + "_check2", "terrain_elevation_5_task_0_hit_bonus_8", 0, {"terrain_elevation": 5, "task": 0, "own_scale": 0, "hit_bonus": 8})
    yield (EXPERIMENT + "_check2", "terrain_elevation_5_task_3", 0, {"terrain_elevation": 5, "task": 3})
    yield (EXPERIMENT + "_check2", "terrain_elevation_5_task_2", 0, {"terrain_elevation": 5, "task": 2})


def ablation_jobs():
    # Is it multi-agent? Switch off one coupling at a time; pairs with the main-grid runs
    # of the same elevation, task and run_id.
    for run_id in range(RUNS):
        for level in (3, 5):
            # reward coupling: own extinguishing only
            yield (EXPERIMENT + "_ablation", f"terrain_elevation_{level}_task_0_own_weight_1", run_id,
                   {"terrain_elevation": level, "task": 0, "own_weight": 1})
            # information coupling: no neighbour observations
            yield (EXPERIMENT + "_ablation", f"terrain_elevation_{level}_task_0_neighbour_observations_0", run_id,
                   {"terrain_elevation": level, "task": 0, "neighbour_observations": 0})
            # fire information: only the nearest burning tree within 150 units, no fire map
            yield (EXPERIMENT + "_ablation", f"terrain_elevation_{level}_task_0_fire_observation_range_150", run_id,
                   {"terrain_elevation": level, "task": 0, "fire_observation_range": 150, "fire_map": 0})


def agent_count_jobs():
    for run_id in range(RUNS):
        # the player caps agent_count at the default (3)
        for count in (1, 2, 3):
            yield (EXPERIMENT + "_agent_count", f"terrain_elevation_5_task_0_agent_count_{count}", run_id,
                   {"terrain_elevation": 5, "task": 0, "agent_count": count})


def heldout_jobs():
    # policies trained on odd elevations tested on the even ones without further training
    for run_id in range(RUNS):
        for source_level in (1, 3, 5):
            source = HIVEX / "results" / EXPERIMENT / "train" / \
                f"{EXPERIMENT}_terrain_elevation_{source_level}_task_0_run_id_{run_id}_train"
            for level in (2, 4):
                yield (EXPERIMENT + "_heldout", f"terrain_elevation_{level}_task_0_from_{source_level}", run_id,
                       {"terrain_elevation": level, "task": 0, "_init_from": source})


def episode_length_jobs():
    # Episode length ablation: is 2000 steps (400 decisions, as in DBR and OPC) enough for the
    # main task, or does the fire need the 3000-step horizon? Pairs with the main-grid runs of
    # the same elevation and run_id (3000 steps); the test budget scales with the length.
    for run_id in range(RUNS):
        for level in (1, 3, 5):
            yield (EXPERIMENT + "_episode_length", f"terrain_elevation_{level}_task_0_episode_length_2000", run_id,
                   {"terrain_elevation": level, "task": 0, "episode_length": 2000})


def jobs():
    if JOB_SET == "smoke":
        yield from smoke_jobs(); return
    if JOB_SET == "check":
        yield from check_jobs(); return
    if JOB_SET == "check2":
        yield from check2_jobs(); return
    if JOB_SET == "ablation":
        yield from ablation_jobs(); return
    if JOB_SET == "agent_count":
        yield from agent_count_jobs(); return
    if JOB_SET == "heldout":
        yield from heldout_jobs(); return
    if JOB_SET == "episode_length":
        yield from episode_length_jobs(); return
    # main grid, ordered so early results cover every task and elevation
    for run_id in range(RUNS):
        for task in range(9):
            for level in LEVELS:
                yield (EXPERIMENT, f"terrain_elevation_{level}_task_{task}", run_id,
                       {"terrain_elevation": level, "task": task})


def write_config(name, params, run_id, test, init_path=None):
    cfg = copy.deepcopy(yaml.safe_load(open(BASE_CONFIG)))
    cfg.pop("environment", None)  # release lookup key; mlagents-learn rejects unknown options
    cfg["env_settings"]["env_path"] = ENV_PATH.as_posix()
    cfg["env_settings"]["num_envs"] = NUM_ENVS
    cfg["env_settings"]["seed"] = (6000 if test else 5000) + run_id
    cfg["environment_parameters"] = {k: v for k, v in params.items() if not k.startswith("_")}
    behavior = cfg["behaviors"]["Agent"]
    behavior["max_steps"] = 1000000 if name.startswith(EXPERIMENT + "_check") else TRAIN_MAX_STEPS.get(params.get("task", 0), 1000000)
    if test:
        behavior["hyperparameters"]["learning_rate"] = 0
        behavior["hyperparameters"]["learning_rate_schedule"] = "constant"
        # test budget per plane: TEST_MAX_STEPS is for 3 planes; scale with the agent count so every
        # plane completes the same number of episodes
        length = params.get("episode_length", EPISODE_LENGTH) / EPISODE_LENGTH
        behavior["max_steps"] = int(TEST_MAX_STEPS * params.get("agent_count", 3) / 3 * length)
        behavior["summary_freq"] = int(1800 * length)  # one episode (600 decisions x 3 planes) per test summary
        behavior["init_path"] = init_path
    path = CONFIGS / f"{name}_{'test' if test else 'train'}.yaml"
    yaml.safe_dump(cfg, open(path, "w"), default_flow_style=False)
    return path


def run(cfg_path, run_id_str, port, log_name, resume=False, force=False):
    cmd = [LEARN, cfg_path.as_posix(), f"--run-id={run_id_str}", f"--base-port={port}"]
    if resume:
        cmd.append("--resume")
    if force:
        cmd.append("--force")  # a test folder without Agent.onnx is a killed test: overwrite it
    with open(LOGS / log_name, "a") as f:
        return subprocess.run(cmd, cwd=HIVEX, stdout=f, stderr=subprocess.STDOUT).returncode


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(OUT / "driver.log", "a") as f:
        f.write(line + "\n")


def run_job(spec, port):
    experiment, suffix, run_id, params = spec
    name = f"{experiment}_{suffix}_run_id_{run_id}"
    train_dir = HIVEX / "results" / experiment / "train" / f"{name}_train"
    test_dir = HIVEX / "results" / experiment / "test" / f"{name}_test"
    if "_init_from" in params:  # test-only job using another run's trained policy
        train_dir = Path(params["_init_from"])
        if not (train_dir / "Agent.onnx").exists():
            return name, "source policy missing"

    if not (train_dir / "Agent.onnx").exists():
        # resume only from a real checkpoint; a folder without one is a run that died at
        # start-up and is overwritten
        resume = (train_dir / "Agent" / "checkpoint.pt").exists()
        force = train_dir.exists() and not resume
        if resume:
            log(f"[{name}] incomplete train dir, resuming")
        elif force:
            log(f"[{name}] train dir without checkpoint, starting over")
        t0 = time.time()
        cfg = write_config(name, params, run_id, test=False)
        rc = run(cfg, f"{experiment}/train/{name}_train", port, f"{name}_train.log", resume=resume, force=force)
        log(f"[{name}] train rc={rc} {(time.time() - t0) / 60:.1f} min")
        if rc != 0 or not (train_dir / "Agent.onnx").exists():
            return name, "train failed"

    if not (test_dir / "Agent.onnx").exists():
        t0 = time.time()
        cfg = write_config(name, params, run_id, test=True,
                           init_path=(train_dir / "Agent" / "checkpoint.pt").as_posix())
        rc = run(cfg, f"{experiment}/test/{name}_test", port + 10, f"{name}_test.log",
                 resume=False, force=test_dir.exists())
        log(f"[{name}] test rc={rc} {(time.time() - t0) / 60:.1f} min")
        if rc != 0:
            return name, "test failed"
    return name, "ok"


def job(spec):
    port = SLOTS.get()
    try:
        return run_job(spec, port)
    except Exception as e:  # keep the pool alive; the job is retried on the next start
        return f"{spec[0]}_{spec[1]}_run_id_{spec[2]}", f"error {e!r}"
    finally:
        SLOTS.put(port)


if __name__ == "__main__":
    CONFIGS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    all_jobs = list(jobs())
    log(f"starting {len(all_jobs)} jobs ({JOB_SET}), {PARALLEL} in parallel")
    with ThreadPool(PARALLEL) as pool:
        for name, status in pool.imap_unordered(job, all_jobs):
            log(f"DONE {name}: {status}")
    log("all jobs finished")
