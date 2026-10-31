"""Parallel, resumable Wildfire Resource Management baseline runner.

Mirrors hivex's ml_agents train_test_pipeline (same run names and results layout under
D:/dev/hivex/results) but gives every run its own seed, uses several envs per run, caps the
test length and runs several jobs at once. Each job trains, then tests the trained policy
with the learning rate set to 0 on a different seed. Re-running skips finished runs and
resumes interrupted training.

usage: run_baselines.py [parallel] [smoke|main|ablation|heldout]

WRM_ENV overrides the player path (smoke runs on a staged build).
"""
import copy
import queue
import subprocess
import sys
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import os

import yaml

HIVEX = Path("D:/dev/hivex")
ML = HIVEX / "src/hivex/training/baseline/ml_agents"
BASE_CONFIG = ML / "configs/mlagents/WildfireResourceManagement_hivex.yaml"
ENV_PATH = Path(os.environ.get("WRM_ENV", ML / "dev_environments/Hivex_WildfireResourceManagement_win/Hivex_WildfireResourceManagement.exe"))
LEARN = "C:/Users/pdsie/anaconda3/envs/hivex-research-mlagents/Scripts/mlagents-learn.exe"
OUT = HIVEX / "results" / "_wrm_driver"  # generated configs, per-run logs, driver.log
CONFIGS = OUT / "configs"
LOGS = OUT / "logs"

PARALLEL = int(sys.argv[1]) if len(sys.argv) > 1 else 3
JOB_SET = sys.argv[2] if len(sys.argv) > 2 else "main"
NUM_ENVS = 4
TEST_MAX_STEPS = 27000  # 10 episodes x 9 towers x 300 decisions
TRAIN_MAX_STEPS = {0: int(os.environ.get("WRM_STEPS", 2000000)), 1: int(os.environ.get("WRM_STEPS", 2000000)), 2: int(os.environ.get("WRM_STEPS", 2000000))}
RUNS = 3
TASKS = range(3)
LEVELS = range(1, 6)
EXPERIMENT = "WildfireResourceManagement"
ABLATION_LEVEL = 3

# each running job owns one block of 20 ports (train: +0..3, test: +10..13); blocks with a port
# already taken by another program (e.g. Windows Delivery Optimization on 7680) are skipped


def _block_free(base):
    import socket
    for p in list(range(base, base + 4)) + list(range(base + 10, base + 14)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("0.0.0.0", p))
            except OSError:
                return False
    return True


SLOTS = queue.Queue()
_base = int(os.environ.get("WRM_PORT_BASE", 8100))
while SLOTS.qsize() < PARALLEL:
    if _block_free(_base):
        SLOTS.put(_base)
    _base += 20


SMOKE = os.environ.get("WRM_SMOKE_NAME", "_wrm_smoke")
SMOKE_TASKS = [int(t) for t in os.environ.get("WRM_SMOKE_TASKS", "0,2").split(",")]


def smoke_jobs():
    for task in SMOKE_TASKS:
        yield (SMOKE, f"terrain_elevation_{ABLATION_LEVEL}_task_{task}", 0, {"terrain_elevation": ABLATION_LEVEL, "task": task})


def ablation_jobs():
    # Is it multi-agent? Switch off one coupling at a time; pairs with the main-grid runs of the
    # same level, task and run_id. The reward couplings are tasks 1 (own only) and 2 (team only).
    variants = [
        ("neighbour_observations_0", {"neighbour_observations": 0}),  # information: no neighbours
        ("support_coupling_0", {"support_coupling": 0}),              # reward: own terms ignore others' support
    ]
    for run_id in range(RUNS):
        for suffix, extra in variants:
            yield (EXPERIMENT + "_ablation", f"terrain_elevation_{ABLATION_LEVEL}_task_0_{suffix}", run_id,
                   dict({"terrain_elevation": ABLATION_LEVEL, "task": 0}, **extra))


def heldout_jobs():
    # policies trained on levels 1, 3, 5 tested on 2 and 4 without further training
    for run_id in range(RUNS):
        for source_level in (1, 3, 5):
            source = HIVEX / "results" / EXPERIMENT / "train" /                 f"{EXPERIMENT}_terrain_elevation_{source_level}_task_0_run_id_{run_id}_train"
            for level in (2, 4):
                yield (EXPERIMENT + "_heldout", f"terrain_elevation_{level}_task_0_from_{source_level}", run_id,
                       {"terrain_elevation": level, "task": 0, "_init_from": source})


def reference_test_jobs():
    # the built-in policies through the PPO test protocol (seed 6000 + run id, 10 episodes, 4 envs),
    # so references and PPO are measured on the same distribution of worlds; the loaded policy is
    # ignored (reference_policy overrides every action)
    for run_id in range(RUNS):
        for task in TASKS:
            for level in LEVELS:
                source = HIVEX / "results" / EXPERIMENT / "train" / f"{EXPERIMENT}_terrain_elevation_{level}_task_{task}_run_id_{run_id}_train"
                for code, name in ((2, "rule"), (1, "random")):
                    yield (EXPERIMENT + "_reference", f"terrain_elevation_{level}_task_{task}_{name}", run_id,
                           {"terrain_elevation": level, "task": task, "reference_policy": code, "_init_from": source})


def jobs():
    if JOB_SET == "reftest":
        yield from reference_test_jobs(); return
    if JOB_SET == "smoke":
        yield from smoke_jobs(); return
    if JOB_SET == "ablation":
        yield from ablation_jobs(); return
    if JOB_SET == "heldout":
        yield from heldout_jobs(); return
    # main grid, ordered so early results cover every task and level
    for run_id in range(RUNS):
        for task in TASKS:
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
    if "WRM_BETA" in os.environ:
        behavior["hyperparameters"]["beta"] = float(os.environ["WRM_BETA"])
    behavior["max_steps"] = TRAIN_MAX_STEPS.get(params.get("task", 0), 1000000)
    if test:
        behavior["hyperparameters"]["learning_rate"] = 0
        behavior["hyperparameters"]["learning_rate_schedule"] = "constant"
        behavior["max_steps"] = TEST_MAX_STEPS
        behavior["summary_freq"] = 2700  # one episode (300 decisions x 9 towers) per test summary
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


def final_steps(run_dir):
    """Steps of the run's final checkpoint (0 if none). A killed trainer still writes Agent.onnx,
    so the presence of Agent.onnx alone does not mean training finished."""
    import json
    status = Path(run_dir) / "run_logs" / "training_status.json"
    try:
        return int(json.load(open(status))["Agent"]["final_checkpoint"]["steps"])
    except Exception:
        return 0


def train_complete(run_dir, task):
    return (Path(run_dir) / "Agent.onnx").exists() and final_steps(run_dir) >= TRAIN_MAX_STEPS.get(task, 1000000)


def test_valid(test_dir, train_dir):
    """A test counts if it finished and was made from the current final policy of its train run."""
    marker = Path(test_dir) / "tested_train_steps.txt"
    return (Path(test_dir) / "Agent.onnx").exists() and marker.exists() and         marker.read_text().strip() == str(final_steps(train_dir))


def run_job(spec, port):
    experiment, suffix, run_id, params = spec
    name = f"{experiment}_{suffix}_run_id_{run_id}"
    train_dir = HIVEX / "results" / experiment / "train" / f"{name}_train"
    test_dir = HIVEX / "results" / experiment / "test" / f"{name}_test"
    task = params.get("task", 0)
    if "_init_from" in params:  # test-only job using another run's trained policy
        train_dir = Path(params["_init_from"])
        if not train_complete(train_dir, task):
            return name, "source policy missing"

    if not train_complete(train_dir, task):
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
        for attempt in range(3):
            # same start-up crash as for tests: retry when the trainer dies within the first minute
            t1 = time.time()
            rc = run(cfg, f"{experiment}/train/{name}_train", port, f"{name}_train.log", resume=resume, force=force)
            log(f"[{name}] train rc={rc} {(time.time() - t0) / 60:.1f} min (attempt {attempt + 1})")
            if rc == 0 or time.time() - t1 > 60:
                break
            time.sleep(30)
            resume = (train_dir / "Agent" / "checkpoint.pt").exists()
            force = train_dir.exists() and not resume
        if rc != 0 or not train_complete(train_dir, task):
            return name, "train failed"

    if not test_valid(test_dir, train_dir):
        t0 = time.time()
        cfg = write_config(name, params, run_id, test=True,
                           init_path=(train_dir / "Agent" / "checkpoint.pt").as_posix())
        # a test started right after training sometimes crashes at start-up (trainer exit
        # 0xC0000409, broken pipe); retry a few times
        for attempt in range(3):
            if attempt:
                time.sleep(30)
            rc = run(cfg, f"{experiment}/test/{name}_test", port + 10, f"{name}_test.log",
                     resume=False, force=test_dir.exists())
            log(f"[{name}] test rc={rc} {(time.time() - t0) / 60:.1f} min (attempt {attempt + 1})")
            if rc == 0:
                break
        if rc != 0 or final_steps(test_dir) < TEST_MAX_STEPS * 0.99:
            return name, "test failed"
        (test_dir / "tested_train_steps.txt").write_text(str(final_steps(train_dir)))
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
