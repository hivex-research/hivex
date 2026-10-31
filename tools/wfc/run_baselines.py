"""Parallel, resumable Wind Farm Control baseline runner.

Mirrors hivex's ml_agents train_test_pipeline (same run names and results layout under
D:/dev/hivex/results) but gives every run its own seed, uses 4 envs per run, caps the
test length and runs several jobs at once. Each job trains, then tests the trained policy
with the learning rate set to 0 on a different seed. Re-running skips finished runs and
resumes interrupted training.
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
BASE_CONFIG = ML / "configs/mlagents/WindFarmControl_hivex.yaml"
ENV_PATH = ML / "dev_environments/Hivex_WindFarmControl_win/Hivex_WindfarmControl.exe"
LEARN = "C:/Users/pdsie/anaconda3/envs/hivex-research-mlagents/Scripts/mlagents-learn.exe"
OUT = HIVEX / "results" / "_wfc_driver"  # generated configs, per-run logs, driver.log
CONFIGS = OUT / "configs"
LOGS = OUT / "logs"

# usage: run_baselines.py [parallel] [main|ablation|heldout]
PARALLEL = int(sys.argv[1]) if len(sys.argv) > 1 else 6
JOB_SET = sys.argv[2] if len(sys.argv) > 2 else "main"
NUM_ENVS = 4
TEST_MAX_STEPS = 32000  # 10 episodes x 8 turbines x 400 decisions (a decision every 5 steps since 2026-10-31)
RUNS = 3

# each running job owns one block of 20 ports (train: +0..3, test: +10..13)
SLOTS = queue.Queue()
for _slot in range(PARALLEL):
    SLOTS.put(7000 + 20 * _slot)


def ablation_jobs():
    # Is it multi-agent? Switch off one coupling at a time; pairs with the main-grid runs
    # of the same pattern, task and run_id.
    for run_id in range(RUNS):
        # physical coupling: no wakes (shared vs own reward should no longer differ)
        for task in (0, 2):
            for pattern in (1, 2):
                yield ("WindFarmControl_ablation", f"pattern_{pattern}_task_{task}_wake_0", run_id,
                       {"pattern": pattern, "task": task, "wake": 0})
        # information coupling: no neighbour observations
        for task, pattern in ((0, 1), (0, 2), (1, 0), (1, 2)):
            yield ("WindFarmControl_ablation", f"pattern_{pattern}_task_{task}_neighbour_observations_0",
                   run_id, {"pattern": pattern, "task": task, "neighbour_observations": 0})


def heldout_jobs():
    # Held-out layouts: policies trained on random layouts (pattern 8), tested without further
    # training on each fixed layout (patterns 0-7), which they never saw. Test-only jobs.
    for run_id in range(RUNS):
        for task in (0, 1):
            source = HIVEX / "results" / "WindFarmControl" / "train" / \
                f"WindFarmControl_pattern_8_task_{task}_run_id_{run_id}_train"
            for pattern in range(8):
                yield ("WindFarmControl_heldout", f"pattern_{pattern}_task_{task}_from_pattern_8", run_id,
                       {"pattern": pattern, "task": task, "_init_from": source})


def jobs():
    if JOB_SET == "ablation":
        yield from ablation_jobs()
        return
    if JOB_SET == "heldout":
        yield from heldout_jobs()
        return
    # main grid, ordered so early results cover every task and pattern
    for run_id in range(RUNS):
        for task in (0, 1, 2):
            for pattern in range(9):
                yield ("WindFarmControl", f"pattern_{pattern}_task_{task}", run_id,
                       {"pattern": pattern, "task": task})
    # agent-count scalability (Random layout, main task)
    for run_id in range(RUNS):
        # the player caps agent_count at the default (8)
        for count in (1, 2, 4, 8):
            yield ("WindFarmControl_agent_count", f"pattern_8_task_0_agent_count_{count}", run_id,
                   {"pattern": 8, "task": 0, "agent_count": count})


def write_config(name, params, run_id, test, init_path=None):
    cfg = copy.deepcopy(yaml.safe_load(open(BASE_CONFIG)))
    cfg.pop("environment", None)  # release lookup key; mlagents-learn rejects unknown options
    cfg["env_settings"]["env_path"] = ENV_PATH.as_posix()
    cfg["env_settings"]["num_envs"] = NUM_ENVS
    cfg["env_settings"]["seed"] = (6000 if test else 5000) + run_id
    cfg["environment_parameters"] = {k: v for k, v in params.items() if not k.startswith("_")}
    behavior = cfg["behaviors"]["Agent"]
    if test:
        behavior["hyperparameters"]["learning_rate"] = 0
        behavior["hyperparameters"]["learning_rate_schedule"] = "constant"
        behavior["max_steps"] = TEST_MAX_STEPS
        behavior["init_path"] = init_path
    path = CONFIGS / f"{name}_{'test' if test else 'train'}.yaml"
    yaml.safe_dump(cfg, open(path, "w"), default_flow_style=False)
    return path


def run(cfg_path, run_id_str, port, log_name, resume=False):
    cmd = [LEARN, cfg_path.as_posix(), f"--run-id={run_id_str}", f"--base-port={port}"]
    if resume:
        cmd.append("--resume")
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
        resume = train_dir.exists()
        if resume:
            log(f"[{name}] incomplete train dir, resuming")
        t0 = time.time()
        cfg = write_config(name, params, run_id, test=False)
        rc = run(cfg, f"{experiment}/train/{name}_train", port, f"{name}_train.log", resume=resume)
        log(f"[{name}] train rc={rc} {(time.time() - t0) / 60:.1f} min")
        if rc != 0 or not (train_dir / "Agent.onnx").exists():
            return name, "train failed"

    if not (test_dir / "Agent.onnx").exists():
        t0 = time.time()
        cfg = write_config(name, params, run_id, test=True,
                           init_path=(train_dir / "Agent" / "checkpoint.pt").as_posix())
        rc = run(cfg, f"{experiment}/test/{name}_test", port + 10, f"{name}_test.log",
                 resume=False)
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
    log(f"starting {len(all_jobs)} jobs, {PARALLEL} in parallel")
    with ThreadPool(PARALLEL) as pool:
        for name, status in pool.imap_unordered(job, all_jobs):
            log(f"DONE {name}: {status}")
    log("all jobs finished")
