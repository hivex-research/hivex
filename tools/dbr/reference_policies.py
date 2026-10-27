"""Reference returns for Drone-Based Reforestation: no-op, random and rule-based policies built
into the player (`reference_policy` env param).

    python reference_policies.py <player.exe> [episodes] [task,task,...] [level,level,...] [k=v,...] [policies]

Prints one JSON line per task, terrain level and policy with the mean return per drone-episode
and the environment statistics (restored area, pods, sorties, ...). The references do not use the
camera, so the player runs without graphics and with `visual_observations 0`.
"""
import sys, json, itertools, os
import numpy as np
from multiprocessing import Pool
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE = sys.argv[1]
EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 4
TASKS = [int(t) for t in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0]
LEVELS = [int(d) for d in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1, 3, 5]
EXTRA = dict((k, float(v)) for k, v in (kv.split("=") for kv in sys.argv[5].split(","))) if len(sys.argv) > 5 and sys.argv[5] else {}
POLICY_NAMES = sys.argv[6].split(",") if len(sys.argv) > 6 else ["noop", "random", "rulebased"]
POLICIES = {"noop": 0, "random": 1, "rulebased": 2}
EPISODE_LENGTH = int(EXTRA.get("episode_length", 2000))  # the survey task uses 1000; the loop stops on episode count
PREFIX = "DroneBasedReforestation"


def run(args):
    try:
        return run_job(args)
    except Exception as e:  # a lost Unity worker must not end the sweep
        wid, task, level, pol, extra = args
        return {"task": task, "level": level, "policy": pol, "extra": extra, "error": repr(e)}


def run_job(args):
    wid, task, level, pol, extra = args
    params = EnvironmentParametersChannel(); stats = StatsSideChannel(); eng = EngineConfigurationChannel()
    params.set_float_parameter("task", task); params.set_float_parameter("terrain_elevation", level)
    params.set_float_parameter("reference_policy", POLICIES[pol]); params.set_float_parameter("seed", 1234)
    params.set_float_parameter("visual_observations", 0)
    params.set_float_parameter("worker_seed_offset", 0)  # same worlds for every policy (paired)
    for k, v in extra.items():
        params.set_float_parameter(k, v)
    env = UnityEnvironment(EXE, worker_id=wid, no_graphics=True, side_channels=[params, stats, eng], seed=1, timeout_wait=300)
    eng.set_configuration_parameters(time_scale=20)
    env.reset()
    name = list(env.behavior_specs)[0]
    spec = env.behavior_specs[name]
    ret, done_returns, steps, agg = {}, [], 0, {}
    n_agents = None
    decisions = EPISODE_LENGTH // int(extra.get("decision_period", 5)) + 2
    while (n_agents is None or len(done_returns) < EPISODES * n_agents) and steps < decisions * (EPISODES + 1):
        d, t = env.get_steps(name)
        if n_agents is None and len(d) > 0:
            n_agents = len(d)
        for a, r in zip(t.agent_id, t.reward):
            done_returns.append(ret.pop(a, 0.0) + r)
        for a, r in zip(d.agent_id, d.reward):
            ret[a] = ret.get(a, 0.0) + r
        if len(d) > 0:
            env.set_actions(name, spec.action_spec.empty_action(len(d)))
        env.step(); steps += 1
        for k, v in stats.get_and_reset_stats().items():
            agg.setdefault(k, []).extend(x[0] for x in v)
    obs = [o.shape for o in spec.observation_specs]
    env.close()
    out = {"task": task, "level": level, "policy": pol, "extra": extra,
           "return": float(np.mean(done_returns)) if done_returns else None,
           "return_sd": float(np.std(done_returns)) if done_returns else None,
           "n": len(done_returns), "steps": steps, "obs": obs}
    for k, v in agg.items():
        if k.startswith(PREFIX):
            out[k.split("/")[-1]] = round(float(np.mean(v)), 3)
            out[k.split("/")[-1] + " sd"] = round(float(np.std(v)), 3)
    return out


if __name__ == "__main__":
    workers = int(os.environ.get("DBR_REF_WORKERS", "6"))
    base = int(os.environ.get("DBR_REF_BASE_WORKER", "60"))
    jobs = [(base + i, t, l, p, EXTRA) for i, (t, l, p) in enumerate(itertools.product(TASKS, LEVELS, POLICY_NAMES))]
    with Pool(workers) as pool:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), flush=True)
