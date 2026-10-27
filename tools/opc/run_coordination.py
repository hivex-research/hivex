"""IPPO vs MAPPO on Ocean Plastic Collection (main task, grid sensor off),
one process per (algorithm, seed).

The TorchRL pipeline runs its seeds sequentially; this launcher writes one experiment
config per seed (seed 5000 + k, experiment name ..._seed<k>) and runs every
(algorithm, seed) pair as its own process, with torch limited to a few threads so the
processes share the CPU. Results land in results_torchrl/<algo>/<experiment>_seed<k>/.

    python tools/opc/run_coordination.py [total_frames] [threads_per_process] [algorithms] [base_port]

A frame is one environment decision step of all vessels (3 agent decisions); the ML-Agents
baseline's 3M agent steps are 600k agent decisions, about 200k frames.
"""
import os
import subprocess
import sys
from pathlib import Path

import yaml

HIVEX = Path(__file__).resolve().parents[2]
BASE = HIVEX / "src/hivex/training/baseline/torchrl/configs/experiments/OceanPlasticCollection_coordination.yaml"
OUT = HIVEX / "results" / "_opc_driver" / "torchrl"
PYTHON = HIVEX / ".venv" / "Scripts" / "python.exe"
ALGORITHMS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["ppo", "mappo"]
SEEDS = 3

TOTAL_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
THREADS = sys.argv[2] if len(sys.argv) > 2 else "2"
# base port; each (algorithm, seed) pair takes a block of 100 (train: +0, test: +1)
BASE_PORT = int(sys.argv[4]) if len(sys.argv) > 4 else 8900

RUNNER = """
import sys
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
            port = BASE_PORT + 100 * (a * SEEDS + k)
            log = open(OUT / f"{algorithm}_seed{k}.log", "w")
            procs.append(subprocess.Popen(
                [str(PYTHON), "-c", RUNNER, str(cfg_path), algorithm, str(port), str(TOTAL_FRAMES)],
                cwd=HIVEX, env=env, stdout=log, stderr=subprocess.STDOUT))
            print(f"started {algorithm} seed {k} (port {port}, pid {procs[-1].pid})", flush=True)
    codes = [p.wait() for p in procs]
    print("exit codes:", codes, flush=True)


if __name__ == "__main__":
    main()
