"""Pipeline smoke runs on local players: one hard subset per environment, tiny budgets.

    uv run python tools/smoke_align.py mlagents|torchrl [Env ...] [-- extra hivex-baselines flags]

Writes trimmed copies of the shipped configs (one task / level / pattern, one train and one
test run, max_steps = one summary interval, env_path = the dev_environments player) and runs
the real train/test pipelines on them in parallel. The point is the wiring, not learning:
batch mode, num_envs, seed and worker offset, test-config derivation, checkpoint loading,
TorchRL evaluation. Results land in results/<Env>_smoke and results_torchrl/ppo/<Env>_smoke.
"""
import copy
import subprocess
import sys
import yaml
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ML = REPO / "src/hivex/training/baseline/ml_agents"
TORCHRL = REPO / "src/hivex/training/baseline/torchrl"
SMOKE_DIR = ML / "configs/mlagents/smoke"

ENVS = {
    # name: (player exe, hardest cell, base port)
    "AerialWildfireSuppression": ("Hivex_AerialWildfireSuppression_win/Hivex_AerialWildfireSuppression.exe", {"terrain_elevation": 5, "task": 0}, 5100),
    "DroneBasedReforestation": ("Hivex_DroneBasedReforestation_win/Hivex_DroneBasedReforestation.exe", {"terrain_elevation": 5, "task": 0}, 5200),
    "OceanPlasticCollection": ("Hivex_OceanPlasticCollection_win/Hivex_OceanPlasticCollection.exe", {"task": 0}, 5300),
    "WildfireResourceManagement": ("Hivex_WildfireResourceManagement_win/Hivex_WildfireResourceManagement.exe", {"terrain_elevation": 5, "task": 0}, 5400),
    "WindFarmControl": ("Hivex_WindFarmControl_win/Hivex_WindfarmControl.exe", {"pattern": 1, "task": 0}, 5500),
}


def mlagents_configs(env):
    exe, cell, port = ENVS[env]
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    exp = yaml.safe_load((ML / f"configs/experiments/{env}_hivex.yaml").read_text())
    cfg = yaml.safe_load((ML / f"configs/mlagents/{env}_hivex.yaml").read_text())
    cfg = copy.deepcopy(cfg)
    cfg["env_settings"]["env_path"] = f"/dev_environments/{exe}"
    for key, value in cell.items():
        cfg["environment_parameters"][key] = [value]
    behavior = cfg["behaviors"]["Agent"]
    behavior["max_steps"] = behavior["summary_freq"]
    behavior["summary_freq"] = max(1000, behavior["max_steps"] // 2)
    smoke_cfg = SMOKE_DIR / f"{env}_smoke.yaml"
    smoke_cfg.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False))
    smoke_exp = SMOKE_DIR / f"{env}_smoke_experiment.yaml"
    smoke_exp.write_text(yaml.dump({
        "experiment_name": f"{env}_smoke",
        "config_path": "/configs/mlagents/smoke/" + smoke_cfg.name,
        "train_run_count": 1,
        "test_run_count": 1,
        "test_max_steps": max(1000, exp["test_max_steps"] // 10),
    }, default_flow_style=False, sort_keys=False))
    return smoke_exp, port


def run_mlagents(envs):
    procs = []
    for env in envs:
        smoke_exp, port = mlagents_configs(env)
        log = SMOKE_DIR / f"{env}_mlagents.log"
        code = (
            "import sys; sys.path.insert(0, %r); "
            "from train_test_pipeline import run_pipeline; from pathlib import Path; "
            "run_pipeline(config=Path(%r), port=%r)"
        ) % (ML.as_posix(), smoke_exp.as_posix(), str(port))
        procs.append((env, log, subprocess.Popen(
            [sys.executable, "-c", code], cwd=REPO, stdout=open(log, "w"), stderr=subprocess.STDOUT)))
    return procs


def torchrl_algorithm_config():
    # evaluate after every batch with two episodes, so the periodic evaluation is exercised
    cfg = yaml.safe_load((TORCHRL / "configs/algorithms/ppo.yaml").read_text())
    cfg["eval_interval"] = cfg["frames_per_batch"]
    cfg["eval_episodes"] = 2
    path = SMOKE_DIR / "ppo_smoke.yaml"
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False))
    return path


def torchrl_configs(env):
    exe, cell, port = ENVS[env]
    exp = yaml.safe_load((TORCHRL / f"configs/experiments/{env}.yaml").read_text())
    exp = copy.deepcopy(exp)
    exp["experiment_name"] = f"{env}_smoke"
    exp["env_path"] = f"src/hivex/training/baseline/ml_agents/dev_environments/{exe}"
    exp["train_run_count"] = 1
    exp["test_run_count"] = 1
    for key, value in cell.items():
        exp["environment_parameters"][key] = [value]
    smoke_exp = TORCHRL / f"configs/experiments/{env}_smoke.yaml"
    smoke_exp.write_text(yaml.dump(exp, default_flow_style=False, sort_keys=False))
    return smoke_exp, port + 50


def run_torchrl(envs):
    procs = []
    for env in envs:
        smoke_exp, port = torchrl_configs(env)
        log = SMOKE_DIR / f"{env}_torchrl.log"
        extra = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
        cmd = [sys.executable, "-m", "hivex.training.baseline.torchrl.run_baselines",
               "-a", "ppo", "-e", f"{env}_smoke", "--total-frames", "12000", "--base-port", str(port),
               "--algorithm-config", torchrl_algorithm_config().as_posix(), *extra]
        procs.append((env, log, subprocess.Popen(cmd, cwd=REPO, stdout=open(log, "w"), stderr=subprocess.STDOUT)))
    return procs


if __name__ == "__main__":
    mode = sys.argv[1]
    args = sys.argv[2:sys.argv.index("--")] if "--" in sys.argv else sys.argv[2:]
    envs = args or list(ENVS)
    procs = run_mlagents(envs) if mode == "mlagents" else run_torchrl(envs)
    failed = []
    for env, log, p in procs:
        rc = p.wait()
        # the ML-Agents pipeline does not propagate mlagents-learn failures
        text = log.read_text(errors="replace")
        bad = rc != 0 or "Traceback" in text or "Error" in text and "Error deleting folder" not in text
        print(f"{env}: exit {rc}{' FAILED' if bad else ''} ({log})", flush=True)
        if bad:
            failed.append(env)
    sys.exit(1 if failed else 0)
