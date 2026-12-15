"""Training-budget probe: one run per algorithm and task, full budget, learning curves.

    uv run python tools/budget_probe.py configs            # write the <Env>_budget experiment configs
    uv run python tools/budget_probe.py launch [Env ...] [--device cpu|cuda] [--max N]
                                                           # start one detached process per (algorithm, env)
    uv run python tools/budget_probe.py status             # processes alive, runs finished, latest eval
    uv run python tools/budget_probe.py stop               # kill the launched processes
    uv run python tools/budget_probe.py budgets [Env ...] [--write]
                                                           # the budget each task/algorithm curve implies

The algorithm configs carry total_frames = 1M, a number written with the first TorchRL config
and never calibrated. Before the full grid (116 subsets x 3 seeds x 4 algorithms) this probe
trains every task once, at one difficulty level, with the shipped budget, so the eval/* curves
in trackio (project hivex-budget) show where each algorithm/task pair stops improving and the
budget can be cut to that. Players: the aligned builds in ml_agents/dev_environments (no 0.0.0
release exists yet). One process per (algorithm, environment), 18 in all, each with its own
port range; results in results_torchrl/<algo>/<Env>_budget, logs in results_torchrl/budget_probe.

Processes start 20 s apart and train on the CPU by default: the policies are small MLPs, and
18 CUDA contexts plus 36 players on a 24 GB card that also runs the desktop ran out of memory
(torch: CUDA out of memory; players: exit 0xC0000005). Torch is capped at 4 threads per process
so 18 of them do not oversubscribe the cores. `--max N` starts at most N new processes; a later
`launch` skips the ones running or finished.
"""
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
TORCHRL = REPO / "src/hivex/training/baseline/torchrl"
PLAYERS = "src/hivex/training/baseline/ml_agents/dev_environments"
LOG_DIR = REPO / "results_torchrl/budget_probe"
PIDS = LOG_DIR / "pids.json"
PROJECT = "hivex-budget"

# name: (player exe, the one level/pattern the tasks are probed at, port block)
ENVS = {
    "AerialWildfireSuppression": ("Hivex_AerialWildfireSuppression_win/Hivex_AerialWildfireSuppression.exe", {"terrain_elevation": [3]}, 5100),
    "DroneBasedReforestation": ("Hivex_DroneBasedReforestation_win/Hivex_DroneBasedReforestation.exe", {"terrain_elevation": [3]}, 5500),
    "OceanPlasticCollection": ("Hivex_OceanPlasticCollection_win/Hivex_OceanPlasticCollection.exe", {}, 5900),
    "WildfireResourceManagement": ("Hivex_WildfireResourceManagement_win/Hivex_WildfireResourceManagement.exe", {"terrain_elevation": [3]}, 6300),
    "WindFarmControl": ("Hivex_WindFarmControl_win/Hivex_WindfarmControl.exe", {"pattern": [0]}, 6700),
}
ALGORITHMS = ["ppo", "mappo", "happo", "qmix"]
DISCRETE = {"OceanPlasticCollection", "WildfireResourceManagement", "WindFarmControl"}  # QMIX


def env_of(experiment):
    """The environment of an experiment config stem: ``AerialWildfireSuppression_camera`` ->
    ``AerialWildfireSuppression``. The tools take experiment stems wherever they say env."""
    for env in ENVS:
        if experiment == env or experiment.startswith(env + "_"):
            return env
    raise KeyError(f"{experiment}: no known environment prefix ({', '.join(ENVS)})")


def port_block(experiment):
    """Base port of an experiment's probe pairs: the environment's block, 2000 higher for a
    variant experiment so it can probe next to the base one."""
    env = env_of(experiment)
    return ENVS[env][2] + (0 if experiment == env else 2000)


def algorithms_for(env):
    return [a for a in ALGORITHMS if a != "qmix" or env_of(env) in DISCRETE]


def write_configs(experiments=None):
    for env in experiments or list(ENVS):
        exe, level, _ = ENVS[env_of(env)]
        exp = yaml.safe_load((TORCHRL / f"configs/experiments/{env}.yaml").read_text(encoding="utf-8"))
        params = exp["environment_parameters"]
        tasks = params["task"]
        # scalar parameters (camera / grid sensor off for the MLP policies) carry over
        fixed = {k: v for k, v in params.items() if not isinstance(v, list)}
        probe = {
            "experiment_name": f"{env}_budget",
            "env_path": f"{PLAYERS}/{exe}",
            "seed": exp.get("seed", 5000),
            "train_run_count": 1,
            "test_run_count": 1,
            "eval_max_steps": exp["eval_max_steps"],
            "environment_parameters": {**level, "task": tasks, **fixed},
        }
        path = TORCHRL / f"configs/experiments/{env}_budget.yaml"
        header = (f"# Budget probe for {env}: every task once at one level, one seed, the shipped\n"
                  f"# total_frames; see tools/budget_probe.py. Derived from {env}.yaml.\n")
        path.write_text(header + yaml.dump(probe, default_flow_style=False, sort_keys=False), encoding="utf-8")
        print(f"{path.relative_to(REPO)}: {len(tasks)} tasks x {algorithms_for(env)}")


def n_tasks(env):
    cfg = TORCHRL / f"configs/experiments/{env}_budget.yaml"
    return len(yaml.safe_load(cfg.read_text(encoding="utf-8"))["environment_parameters"]["task"])


def done_counts(env, algo):
    root = REPO / "results_torchrl" / algo / f"{env}_budget"
    return {m: len(list((root / m).glob("*/done.json"))) if (root / m).exists() else 0 for m in ("train", "test")}


def finished(env, algo):
    return min(done_counts(env, algo).values()) >= n_tasks(env)


def launch(envs, device="cpu", max_new=None, stagger=20):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pids = json.loads(PIDS.read_text()) if PIDS.exists() else {}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS if os.name == "nt" else 0
    # torch's CPU allocator on Windows is mimalloc, which keeps the pages it frees committed: a
    # learner holding 1-4 GB of live tensors grows to 8-10 GB over hours and twenty of them exceed the
    # machine's commit limit. Purging freed pages at once (MIMALLOC_PURGE_DELAY=0) cut the retained
    # memory of an allocate-and-free test from 5.8 GB to 2.7 GB (2026-11-10).
    env_vars = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "MIMALLOC_PURGE_DELAY": "0"}
  # one torch thread per learner: its MLP is called on a few rows per step, more threads only spin
    started = 0
    for env in envs:
        block = port_block(env)
        for i, algo in enumerate(algorithms_for(env)):
            key = f"{env}:{algo}"
            if key in pids and alive(pids[key]):
                print(f"{key}: already running (pid {pids[key]})")
                continue
            if finished(env, algo):
                print(f"{key}: finished")
                continue
            if max_new is not None and started >= max_new:
                print(f"{key}: not started (--max {max_new})")
                continue
            if started:
                time.sleep(stagger)
            port = block + 100 * i  # a process uses two worker ids per run, well under 100
            log = LOG_DIR / f"{env}_{algo}.log"
            cmd = [sys.executable, "-m", "hivex.training.baseline.torchrl.run_baselines",
                   "-a", algo, "-e", f"{env}_budget", "--base-port", str(port), "--project", PROJECT,
                   "--device", device]
            p = subprocess.Popen(cmd, cwd=REPO, stdout=open(log, "a"), stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, creationflags=flags, env=env_vars)
            pids[key] = p.pid
            started += 1
            print(f"{key}: pid {p.pid}, port {port}, device {device}, log {log.relative_to(REPO)}", flush=True)
            PIDS.write_text(json.dumps(pids, indent=1))
    PIDS.write_text(json.dumps(pids, indent=1))


def alive(pid):
    """Whether ``pid`` is a live Python process (a pid can be reused by another program)."""
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
        rows = [l.strip('"').split('","') for l in out.splitlines() if l.startswith('"')]
        return any(r[1] == str(pid) and "python" in r[0].lower() for r in rows)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def status(envs=None):
    pids = json.loads(PIDS.read_text()) if PIDS.exists() else {}
    for env in envs or list(ENVS):
        n = n_tasks(env)
        for algo in algorithms_for(env):
            key = f"{env}:{algo}"
            root = REPO / "results_torchrl" / algo / f"{env}_budget"
            done = done_counts(env, algo)
            latest = ""
            for run in sorted((root / "train").glob("*/metrics.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:1]:
                evals = [json.loads(l) for l in run.read_text(encoding="utf-8").splitlines() if "eval/return_mean" in l]
                if evals:
                    e = evals[-1]
                    latest = f"{run.parent.name[len(env) + 8:]}: frame {e['step']} eval return {e['eval/return_mean']:.1f} ({len(evals)} points)"
            state = "running" if key in pids and alive(pids[key]) else ("not launched" if key not in pids else "exited")
            if finished(env, algo):
                state = "finished"
            print(f"{key:44} {state:13} train {done['train']}/{n} test {done['test']}/{n}  {latest}")
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Hivex_*", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
        rows = [l.split('","') for l in out.splitlines() if l.startswith('"')]
        mb = sum(int("".join(ch for ch in r[4] if ch.isdigit())) for r in rows) // 1024 if rows else 0
        print(f"{len(rows)} Unity players, {mb} MB working set in total")


PROBE_FRAMES = 1_000_000
GAIN_FRACTION = 0.9  # the budget is where the curve has made this share of its gain...
MARGIN = 1.5  # ...times this, for the difficulty levels / patterns the probe did not run
ROUND_TO = 100_000
MIN_BUDGET = 300_000  # a curve of at least seven evaluations, and room beyond one eval point


def curve(path):
    """``[(frames, eval return mean)]`` of a run's metrics.jsonl."""
    pts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "eval/return_mean" in r:
            pts.append((r["step"], r["eval/return_mean"]))
    return sorted(pts)


def budget_from_curve(pts):
    """``(budget, frames_at_90%, peak_frames, first, peak, last)``: the probe budget when the
    curve never gained or is still climbing at its end, else ``MARGIN`` times the first
    evaluation at ``GAIN_FRACTION`` of the gain, rounded up to ``ROUND_TO`` and capped."""
    f0, r0 = pts[0]
    fp, rp = max(pts, key=lambda p: p[1])
    gain = rp - r0
    if gain <= 0 or fp == pts[-1][0]:
        return PROBE_FRAMES, None, fp, r0, rp, pts[-1][1]
    f90 = next(f for f, r in pts if r >= r0 + GAIN_FRACTION * gain)
    budget = min(PROBE_FRAMES, max(MIN_BUDGET, int(math.ceil(MARGIN * f90 / ROUND_TO) * ROUND_TO)))
    return budget, f90, fp, r0, rp, pts[-1][1]


def budgets(envs, write=False):
    for env in envs:
        exp = yaml.safe_load((TORCHRL / f"configs/experiments/{env}_budget.yaml").read_text(encoding="utf-8"))
        tasks = exp["environment_parameters"]["task"]
        table = {}
        print(f"== {env}")
        for algo in algorithms_for(env):
            train = REPO / "results_torchrl" / algo / f"{env}_budget" / "train"
            for task in tasks:
                runs = [r for r in train.glob(f"*_task_{task}_*") if (r / "done.json").exists()] if train.exists() else []
                if not runs:
                    print(f"  {algo:5} task {task}: no finished run")
                    continue
                pts = curve(runs[0] / "metrics.jsonl")
                budget, f90, fp, r0, rp, last = budget_from_curve(pts)
                table.setdefault(task, {})[algo] = budget
                why = f"90% of gain at {f90 // 1000}k" if f90 else ("no gain" if rp <= r0 else "still climbing at the end")
                print(f"  {algo:5} task {task}: {budget // 1000:5}k   first {r0:8.1f}  peak {rp:8.1f} @{fp // 1000:4}k  last {last:8.1f}   {why}")
        if not table:
            continue
        spec = {"default": PROBE_FRAMES, "tasks": {t: dict(sorted(a.items())) for t, a in sorted(table.items())}}
        block = yaml.dump({"total_frames": spec}, default_flow_style=None, sort_keys=False)
        print(block)
        if write:
            write_budget(env, block)


def write_budget(env, block):
    """Put ``block`` (a ``total_frames`` YAML mapping) into the experiment config after
    ``seed``, replacing a previous one and its probe comment."""
    path = TORCHRL / f"configs/experiments/{env}.yaml"
    s = path.read_text(encoding="utf-8")
    # a previous total_frames block: the comment lines directly above it, the key and its
    # indented continuation
    s = re.sub(r"(?:^#[^\n]*\n)*^total_frames:[^\n]*\n(?:^[ \t]+[^\n]*\n)*", "", s, flags=re.M)
    header = (f"# Budgets from the probe curves (tools/budget_probe.py budgets, {date.today()}): {int(MARGIN * 100)}% of the\n"
              f"# frames where each task/algorithm curve made {int(GAIN_FRACTION * 100)}% of its gain, rounded up to {ROUND_TO // 1000}k; 1M where\n"
              f"# it was still climbing, at least {MIN_BUDGET // 1000}k. The probe ran one difficulty level / pattern, one seed.\n")
    m = re.search(r"^seed:[^\n]*\n", s, flags=re.M)
    assert m, f"no seed line in {path}"
    s = s[: m.end()] + header + block + s[m.end():]
    path.write_text(s, encoding="utf-8")
    print(f"written to {path.relative_to(REPO)}")


def stop():
    pids = json.loads(PIDS.read_text()) if PIDS.exists() else {}
    for key, pid in pids.items():
        if alive(pid):
            # /T takes the Unity players spawned by the pipeline down with it
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)] if os.name == "nt" else ["kill", str(pid)],
                           capture_output=True)
            print(f"{key}: stopped pid {pid}")
    PIDS.unlink(missing_ok=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "status"
    if mode == "configs":
        write_configs(sys.argv[2:] or None)
    elif mode == "launch":
        args = sys.argv[2:]
        device = args.pop(args.index("--device") + 1) if "--device" in args else "cpu"
        args = [a for a in args if a != "--device"]
        max_new = int(args.pop(args.index("--max") + 1)) if "--max" in args else None
        args = [a for a in args if a != "--max"]
        write_configs(args or None)
        launch(args or list(ENVS), device=device, max_new=max_new)
    elif mode == "status":
        status(sys.argv[2:] or None)
    elif mode == "stop":
        stop()
    elif mode == "budgets":
        args = sys.argv[2:]
        write = "--write" in args
        envs = [a for a in args if a != "--write"]
        budgets(envs or list(ENVS), write=write)
    else:
        sys.exit(__doc__)
