"""Reference returns for Aerial Wildfire Suppression: no-op (straight flight), random and
rule-based policies built into the player (`reference_policy` env param).

    python reference_policies.py <player.exe> [episodes] [task,task,...] [elevation,elevation,...]

Prints one JSON line per task, elevation and policy with the mean return per plane-episode and
the environment statistics (forest saved, drops, crashes, ...). The player is run without
graphics; the camera observation is then blank, which the built-in policies do not use.
"""
import sys, json, itertools
import numpy as np
from multiprocessing import Pool
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE = sys.argv[1]
EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 2
TASKS = [int(t) for t in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0]
LEVELS = [int(d) for d in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1, 10]
POLICIES = {"noop": 0, "random": 1, "rulebased": 2}
EPISODE_LENGTH = 3000
PREFIX = "AerialWildfireSuppression"


def run(args):
    try:
        return run_job(args)
    except Exception as e:  # a lost Unity worker must not end the sweep
        wid, task, level, pol, extra = args
        return {"task": task, "elevation": level, "policy": pol, "extra": extra, "error": repr(e)}


def run_job(args):
    wid, task, level, pol, extra = args
    params = EnvironmentParametersChannel(); stats = StatsSideChannel(); eng = EngineConfigurationChannel()
    params.set_float_parameter("task", task); params.set_float_parameter("terrain_elevation", level)
    params.set_float_parameter("reference_policy", POLICIES[pol]); params.set_float_parameter("seed", 1234)
    for k, v in extra.items():
        params.set_float_parameter(k, v)
    env = UnityEnvironment(EXE, worker_id=wid, no_graphics=True, side_channels=[params, stats, eng], seed=1, timeout_wait=180)
    eng.set_configuration_parameters(time_scale=20)
    env.reset()
    name = list(env.behavior_specs)[0]
    spec = env.behavior_specs[name]
    ret, done_returns, steps, agg = {}, [], 0, {}
    n_agents = None
    while (n_agents is None or len(done_returns) < EPISODES * n_agents) and steps < (EPISODE_LENGTH + 50) * EPISODES:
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
    out = {"task": task, "elevation": level, "policy": pol, "extra": extra,
           "return": float(np.mean(done_returns)) if done_returns else None,
           "return_sd": float(np.std(done_returns)) if done_returns else None,
           "n": len(done_returns), "steps": steps, "obs": obs}
    out.update({k.split("/")[-1]: round(float(np.mean(v)), 3) for k, v in agg.items() if k.startswith(PREFIX)})
    return out


if __name__ == "__main__":
    # resume: skip (task, elevation, policy) rows already in the file named by AWS_REF_DONE
    import os
    done = set()
    if os.environ.get("AWS_REF_DONE") and os.path.exists(os.environ["AWS_REF_DONE"]):
        for line in open(os.environ["AWS_REF_DONE"]):
            try:
                r = json.loads(line)
                if "error" not in r:
                    done.add((r["task"], r["elevation"], r["policy"]))
            except ValueError:
                pass
    jobs = []
    for i, (task, level, pol) in enumerate(itertools.product(TASKS, LEVELS, POLICIES)):
        if (task, level, pol) not in done:
            jobs.append((i + 40, task, level, pol, {}))
    with Pool(min(int(sys.argv[5]) if len(sys.argv) > 5 else 6, len(jobs))) as p:
        for r in p.imap(run, jobs):
            print(json.dumps(r), flush=True)
