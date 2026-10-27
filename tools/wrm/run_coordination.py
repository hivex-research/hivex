"""IPPO vs MAPPO on Wildfire Resource Management (main task, terrain level 3),
one process per (algorithm, seed).

The TorchRL pipeline runs its seeds sequentially; this launcher writes one experiment
config per seed (seed 5000 + k, experiment name ..._seed<k>) and runs every
(algorithm, seed) pair as its own process, with torch limited to a few threads so the
processes share the CPU. Results land in results_torchrl/<algo>/<experiment>_seed<k>/.

    python tools/wrm/run_coordination.py [total_frames] [threads_per_process]

A frame is one environment decision step of all towers (9 agent decisions); the ML-Agents
baseline's 2M agent decisions correspond to about 222k frames.
"""
import os
import subprocess
import sys
from pathlib import Path

import yaml

HIVEX = Path(__file__).resolve().parents[2]
BASE = HIVEX / "src/hivex/training/baseline/torchrl/configs/experiments/WildfireResourceManagement_coordination.yaml"
OUT = HIVEX / "results" / "_wrm_driver" / "torchrl"
PYTHON = HIVEX / ".venv" / "Scripts" / "python.exe"
ALGORITHMS = os.environ.get("WRM_ALGOS", "ppo,mappo").split(",")
SEEDS = 3

TOTAL_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 222_000
THREADS = sys.argv[2] if len(sys.argv) > 2 else "2"

RUNNER = """
import logging, sys
# the player's statistics channel is not registered here; its per-step warning filled 15 GB of logs
logging.getLogger("mlagents_envs.side_channel.side_channel_manager").setLevel(logging.ERROR)
from pathlib import Path
from hivex.training.baseline.torchrl.train_test_pipeline import run_pipeline
run_pipeline(experiment_config=Path(sys.argv[1]), algorithm=sys.argv[2],
             base_port=int(sys.argv[3]), total_frames=int(sys.argv[4]))
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(open(BASE))
    env = dict(os.environ, OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS)
    procs = []
    for a, algorithm in enumerate(ALGORITHMS):
        for k in range(SEEDS):
            cfg = dict(base, experiment_name=f"{base['experiment_name']}_seed{k}",
                       seed=base["seed"] + k, train_run_count=1, test_run_count=1)
            cfg_path = OUT / f"{cfg['experiment_name']}.yaml"
            yaml.safe_dump(cfg, open(cfg_path, "w"))
            port = 9600 + 100 * (a * SEEDS + k)
            log = open(OUT / f"{algorithm}_seed{k}.log", "w")
            procs.append(subprocess.Popen(
                [str(PYTHON), "-c", RUNNER, str(cfg_path), algorithm, str(port), str(TOTAL_FRAMES)],
                cwd=HIVEX, env=env, stdout=log, stderr=subprocess.STDOUT))
            print(f"started {algorithm} seed {k} (port {port}, pid {procs[-1].pid})", flush=True)
    codes = [p.wait() for p in procs]
    print("exit codes:", codes, flush=True)


if __name__ == "__main__":
    main()
