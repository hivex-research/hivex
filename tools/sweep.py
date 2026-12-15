"""The main sweep: every algorithm on every task/difficulty permutation, three seeds, in shards.

    uv run python tools/sweep.py launch [Env ...] [--max N] [--shards N] [--device cpu|cuda]
                                                     # start detached shard processes, 20 s apart
    uv run python tools/sweep.py status [Env ...]    # runs finished, shards alive, latest eval
    uv run python tools/sweep.py stop [Env ...]      # kill the launched shard processes
    uv run python tools/sweep.py watch [Env ...] [--slots 20] [--shards N] [--reserve-gb 24] [--per-process-gb 6] [--reserve-ram-gb 6] [--per-process-ram-gb 3]
                                                     # keep that many processes busy until done

One ``hivex-baselines`` process works through an experiment's grid run by run, so one process
per algorithm/environment pair would take WindFarmControl's 81 training runs about five days.
This launcher splits each pair's grid into shards (``--shard i/n`` of ``run_baselines``: every
n-th run from the i-th, the test phase following the shard's own training runs), one detached
process per shard with its own port block, and starts at most ``--max`` new processes per call:
about twenty processes (a one-thread learner and its player each) fill a 32-core machine, so
call ``launch`` again as shards finish (a
shard whose runs are all done, or one still running, is skipped), or leave ``watch`` running:
every ten minutes it counts the live budget-probe and sweep processes and starts what fits
into ``--slots``, probe pairs first (their curves set the budgets of the environments still
waiting), then sweep shards in the order the environments are given (an experiment whose config
has no ``total_frames`` yet waits for its probe), and only as far as the
commit charge and the free physical memory allow (``--reserve-gb``/``--reserve-ram-gb`` kept,
``--per-process-gb``/``--per-process-ram-gb`` per new process).
Results land where a single
process would put them, ``results_torchrl/<algo>/<Env>/{train,test}/<run>/``; the trackio
project is ``hivex-<Env>``; shard logs and pids are in ``results_torchrl/sweep/``.
``Env`` is an experiment config stem: an environment name or a variant such as
``AerialWildfireSuppression_camera`` (its config and results carry that name).

The experiment configs name the 0.0.0 release players, which do not exist before the sweep is
done, so the processes train against the aligned builds in ``ml_agents/dev_environments``
through ``HIVEX_ENVIRONMENTS_DIR`` unless that variable is already set. Training budgets come
from the experiment configs (``total_frames``, calibrated with tools/budget_probe.py).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

import budget_probe
from budget_probe import ENVS, algorithms_for, alive, env_of

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from hivex.training.baseline.torchrl.train_test_pipeline import iter_grid, run_name  # noqa: E402

TORCHRL = REPO / "src/hivex/training/baseline/torchrl"
PLAYERS = REPO / "src/hivex/training/baseline/ml_agents/dev_environments"
LOG_DIR = REPO / "results_torchrl/sweep"
PIDS = LOG_DIR / "pids.json"
BASE_PORT = 10000  # above the budget probe's blocks (5100-7100) and trackio's dashboard (7860)
PORT_BLOCK = 100  # a pipeline process cycles through 100 worker ids (train_test_pipeline.WORKER_IDS)
RUNS_PER_SHARD = 10  # default shard size: about a day of work at 600k-1M frames


def experiment(env):
    return yaml.safe_load((TORCHRL / f"configs/experiments/{env}.yaml").read_text(encoding="utf-8"))


def budgeted(env):
    """Whether an experiment's config carries its training budget (``total_frames``). Sweep
    shards wait for it: the budget probe writes it from its curves, and a run trained at the
    default budget before that would fix its cell at a value the probe never chose."""
    return experiment(env).get("total_frames") is not None


def runs_of(env, mode):
    """``[(run_id, params, run_dir_name)]`` of an experiment in pipeline order."""
    exp = experiment(env)
    count = exp.get(f"{mode}_run_count", 1)
    permutations = list(iter_grid(exp.get("environment_parameters", {})))
    return [(run_id, params, run_name(exp["experiment_name"], params, run_id, mode))
            for run_id in range(count) for params in permutations]


def done(env, algo, mode, names=None):
    root = REPO / "results_torchrl" / algo / env / mode
    names = [n for _, _, n in runs_of(env, mode)] if names is None else names
    return sum((root / n / "done.json").exists() for n in names)


def shard_finished(env, algo, i, n):
    for mode in ("train", "test"):
        names = [name for _, _, name in runs_of(env, mode)][i::n]
        if done(env, algo, mode, names) < len(names):
            return False
    return True


def load_pids():
    return json.loads(PIDS.read_text()) if PIDS.exists() else {}


def shards_for(env, algo, pids, requested):
    """The shard count of a pair: the one its running shards use, else the requested one or
    ``ceil(runs / RUNS_PER_SHARD)``. A pair never mixes shard counts: two splits of one grid
    would train the same run twice at once."""
    running = {int(k.split("/")[-1]) for k, v in pids.items()
               if k.startswith(f"{env}:{algo}:") and alive(v["pid"])}
    if running:
        return running.pop()
    return requested or max(1, math.ceil(len(runs_of(env, "train")) / RUNS_PER_SHARD))


def free_port(pids):
    used = {v["port"] for v in pids.values() if alive(v["pid"])}
    port = BASE_PORT
    while port in used:
        port += PORT_BLOCK
    return port


def launch(envs, max_new=None, shards=None, device="cpu", stagger=20):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pids = load_pids()
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS if os.name == "nt" else 0
    # torch's CPU allocator on Windows is mimalloc, which keeps the pages it frees committed: a
    # learner holding 1-4 GB of live tensors grows to 8-10 GB over hours and twenty of them exceed the
    # machine's commit limit. Purging freed pages at once (MIMALLOC_PURGE_DELAY=0) cut the retained
    # memory of an allocate-and-free test from 5.8 GB to 2.7 GB (2026-11-10).
    env_vars = {"HIVEX_ENVIRONMENTS_DIR": str(PLAYERS), **os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "MIMALLOC_PURGE_DELAY": "0"}
  # one torch thread per learner: its MLP is called on a few rows per step, more threads only spin
    started = 0
    for env in envs:
        if not budgeted(env):
            print(f"{env}: no total_frames in its config yet (budget probe pending), shards not started")
            continue
        for algo in algorithms_for(env):
            n = shards_for(env, algo, pids, shards)
            for i in range(n):
                key = f"{env}:{algo}:{i}/{n}"
                if key in pids and alive(pids[key]["pid"]):
                    continue
                if shard_finished(env, algo, i, n):
                    continue
                if max_new is not None and started >= max_new:
                    print(f"{key}: not started (--max {max_new})")
                    continue
                if started:
                    time.sleep(stagger)
                port = free_port(pids)
                log = LOG_DIR / f"{env}_{algo}_{i}of{n}.log"
                cmd = [sys.executable, "-m", "hivex.training.baseline.torchrl.run_baselines",
                       "-a", algo, "-e", env, "--base-port", str(port), "--project", f"hivex-{env}",
                       "--device", device, "--shard", f"{i}/{n}"]
                p = subprocess.Popen(cmd, cwd=REPO, stdout=open(log, "a"), stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=flags, env=env_vars)
                pids[key] = {"pid": p.pid, "port": port}
                started += 1
                print(f"{key}: pid {p.pid}, port {port}, log {log.relative_to(REPO)}", flush=True)
                PIDS.write_text(json.dumps(pids, indent=1))
    print(f"{started} shard(s) started, {sum(alive(v['pid']) for v in pids.values())} alive")


def latest_eval(env, algo):
    root = REPO / "results_torchrl" / algo / env / "train"
    for run in sorted(root.glob("*/metrics.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:1]:
        evals = [json.loads(l) for l in run.read_text(encoding="utf-8").splitlines() if "eval/return_mean" in l]
        if evals:
            e = evals[-1]
            return f"{run.parent.name[len(env) + 1:]}: frame {e['step']} eval return {e['eval/return_mean']:.1f}"
    return ""


def status(envs):
    pids = load_pids()
    for env in envs:
        n_train, n_test = len(runs_of(env, "train")), len(runs_of(env, "test"))
        for algo in algorithms_for(env):
            shards = [k for k in pids if k.startswith(f"{env}:{algo}:")]
            running = sum(alive(pids[k]["pid"]) for k in shards)
            n = int(shards[0].split("/")[-1]) if shards else 0
            train, test = done(env, algo, "train"), done(env, algo, "test")
            state = "finished" if test >= n_test else (f"{running}/{n} shards running" if shards else "not launched")
            print(f"{env}:{algo:6} {state:22} train {train:3}/{n_train} test {test:3}/{n_test}  {latest_eval(env, algo)}")
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Hivex_*", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
        rows = [l.split('","') for l in out.splitlines() if l.startswith('"')]
        mb = sum(int("".join(ch for ch in r[4] if ch.isdigit())) for r in rows) // 1024 if rows else 0
        print(f"{sum(alive(v['pid']) for v in pids.values())} shard processes alive, "
              f"{len(rows)} Unity players, {mb} MB working set in total")


def stop(envs):
    pids = load_pids()
    for key, v in list(pids.items()):
        if key.split(":")[0] in envs and alive(v["pid"]):
            # /T takes the Unity players spawned by the pipeline down with it
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(v["pid"])] if os.name == "nt" else ["kill", str(v["pid"])],
                           capture_output=True)
            print(f"{key}: stopped pid {v['pid']}")
        if key.split(":")[0] in envs:
            del pids[key]
    PIDS.write_text(json.dumps(pids, indent=1))


def shard_key(key):
    """``"Env:algo:i/n"`` -> ``(env, algo, i, n)``."""
    env, algo, shard = key.split(":")
    i, n = shard.split("/")
    return env, algo, int(i), int(n)


def pending(envs, pids):
    """Shards of ``envs`` neither running nor finished."""
    keys = []
    for env in envs:
        if not budgeted(env):
            continue
        for algo in algorithms_for(env):
            n = shards_for(env, algo, pids, None)
            keys += [f"{env}:{algo}:{i}/{n}" for i in range(n)
                     if not (f"{env}:{algo}:{i}/{n}" in pids and alive(pids[f"{env}:{algo}:{i}/{n}"]["pid"]))
                     and not shard_finished(env, algo, i, n)]
    return keys


def commit_headroom_gb():
    """Commit charge still available (physical memory plus page file), in GB; None off Windows."""
    if os.name != "nt":
        return None
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                    "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                    "ullAvailExtendedVirtual")]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPageFile / 2**30, status.ullAvailPhys / 2**30


def memory_allows(reserve_gb, per_process_gb, reserve_ram_gb, per_process_ram_gb):
    """How many processes may start now without pushing the commit charge or the free physical
    memory into their reserves. A learner's commit grows to 8-9 GB over hours (the Windows heap
    keeps what torch frees), its touched memory is 1-4 GB; past the physical memory the learners
    page against each other at half speed (2026-11-10: 15 learners, 28k page-ins/s), past the
    commit limit they die, and out-of-memory kills cost the current run (2026-11). The commit
    reserve has to cover the growth of the learners already running plus whatever else the
    user starts on the machine: with 12 GB, six learners died on 2026-11-12 when a game took
    11 GB of commit at once, so the default is 24 GB."""
    headroom = commit_headroom_gb()
    if headroom is None:
        return None
    commit, ram = headroom
    return max(0, min(int((commit - reserve_gb) // per_process_gb),
                      int((ram - reserve_ram_gb) // per_process_ram_gb)))


def watch(envs, slots=20, shards=None, interval=600, reserve_gb=24.0, per_process_gb=6.0,
          reserve_ram_gb=6.0, per_process_ram_gb=3.0):
    """Keep ``slots`` processes busy: budget-probe pairs first, then sweep shards, rechecked
    every ``interval`` seconds, until nothing of either is left to run. New processes start
    only while the commit charge leaves ``reserve_gb`` plus ``per_process_gb`` per new process
    and the free physical memory ``reserve_ram_gb`` plus ``per_process_ram_gb``."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        probe_pids = json.loads(budget_probe.PIDS.read_text()) if budget_probe.PIDS.exists() else {}
        # a finished pair's pid may have been reused by another python process
        probe_alive = sum(alive(pid) for key, pid in probe_pids.items() if not budget_probe.finished(*key.split(":")))
        probe_left = [f"{e}:{a}" for e in envs for a in algorithms_for(e)
                      if not budget_probe.finished(e, a) and not (f"{e}:{a}" in probe_pids and alive(probe_pids[f"{e}:{a}"]))]
        pids = load_pids()
        sweep_alive = sum(alive(v["pid"]) for k, v in pids.items() if not shard_finished(*shard_key(k)))
        left = pending(envs, pids)
        free = slots - probe_alive - sweep_alive
        allowed = memory_allows(reserve_gb, per_process_gb, reserve_ram_gb, per_process_ram_gb)
        note = ""
        if allowed is not None and free > allowed:
            commit, ram = commit_headroom_gb()
            note = f" (memory allows {allowed}: {commit:.0f} GB commit headroom, {ram:.1f} GB RAM free)"
            free = allowed
        print(f"{time.strftime('%m-%d %H:%M')} probe {probe_alive} alive {len(probe_left)} to start, "
              f"sweep {sweep_alive} alive {len(left)} to start, {max(free, 0)} free{note}", flush=True)
        if free > 0 and probe_left:
            budget_probe.launch(list(dict.fromkeys(k.split(":")[0] for k in probe_left)), max_new=free)
            free -= min(free, len(probe_left))
        if free > 0 and left:
            launch(envs, max_new=free, shards=shards)
        if not (probe_alive or sweep_alive or probe_left or left):
            print("nothing left to run", flush=True)
            return
        time.sleep(interval)


def option(args, name, cast, default):
    if name in args:
        i = args.index(name)
        value = cast(args[i + 1])
        del args[i:i + 2]
        return value
    return default


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "status"
    args = sys.argv[2:]
    max_new = option(args, "--max", int, None)
    shards = option(args, "--shards", int, None)
    device = option(args, "--device", str, "cpu")
    slots = option(args, "--slots", int, 20)
    reserve_gb = option(args, "--reserve-gb", float, 24.0)
    per_process_gb = option(args, "--per-process-gb", float, 6.0)
    reserve_ram_gb = option(args, "--reserve-ram-gb", float, 6.0)
    per_process_ram_gb = option(args, "--per-process-ram-gb", float, 3.0)
    envs = args or list(ENVS)
    unknown = []
    for e in envs:
        try:
            env_of(e)
        except KeyError:
            unknown.append(e)
        if not (TORCHRL / f"configs/experiments/{e}.yaml").exists():
            unknown.append(e)
    if unknown:
        sys.exit(f"unknown experiment(s) {unknown}: need configs/experiments/<name>.yaml with an "
                 f"environment prefix from {', '.join(ENVS)}")
    if mode == "launch":
        launch(envs, max_new=max_new, shards=shards, device=device)
    elif mode == "status":
        status(envs)
    elif mode == "stop":
        stop(envs)
    elif mode == "watch":
        watch(envs, slots=slots, shards=shards, reserve_gb=reserve_gb, per_process_gb=per_process_gb,
              reserve_ram_gb=reserve_ram_gb, per_process_ram_gb=per_process_ram_gb)
    else:
        sys.exit(__doc__)
