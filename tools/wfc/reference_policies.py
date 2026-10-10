import sys, json, itertools
import numpy as np
from multiprocessing import Pool
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE = sys.argv[1]
EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 2
POLICIES = {"noop": 0, "random": 1, "greedy": 2}

def run(args):
    wid, task, pattern, pol, extra = args
    params = EnvironmentParametersChannel(); stats = StatsSideChannel(); eng = EngineConfigurationChannel()
    params.set_float_parameter("task", task); params.set_float_parameter("pattern", pattern)
    params.set_float_parameter("reference_policy", POLICIES[pol]); params.set_float_parameter("seed", 1234)
    for k, v in extra.items(): params.set_float_parameter(k, v)
    env = UnityEnvironment(EXE, worker_id=wid, no_graphics=True, side_channels=[params, stats, eng], seed=1, timeout_wait=120)
    eng.set_configuration_parameters(time_scale=20)
    env.reset()
    name = list(env.behavior_specs)[0]
    ret, done_returns, steps, agg = {}, [], 0, {}
    n_agents = None
    while (n_agents is None or len(done_returns) < EPISODES * n_agents) and steps < 2100 * EPISODES:
        d, t = env.get_steps(name)
        if n_agents is None and len(d) > 0:
            n_agents = len(d)
        for a, r in zip(t.agent_id, t.reward):
            done_returns.append(ret.pop(a, 0.0) + r)
        for a, r in zip(d.agent_id, d.reward):
            ret[a] = ret.get(a, 0.0) + r
        if len(d) > 0:
            env.set_actions(name, env.behavior_specs[name].action_spec.empty_action(len(d)))
        env.step(); steps += 1
        for k, v in stats.get_and_reset_stats().items():
            agg.setdefault(k, []).extend(x[0] for x in v)
    obs_size = env.behavior_specs[name].observation_specs[0].shape
    env.close()
    out = {"task": task, "pattern": pattern, "policy": pol, "extra": extra, "return": float(np.mean(done_returns)) if done_returns else None,
           "n": len(done_returns), "steps": steps, "obs": obs_size}
    out.update({k.split("/")[-1]: round(float(np.mean(v)), 4) for k, v in agg.items() if k.startswith("WindFarmControl")})
    return out

if __name__ == "__main__":
    jobs = []
    for i, (task, pattern, pol) in enumerate(itertools.product([0, 1], range(9), POLICIES)):
        jobs.append((i + 40, task, pattern, pol, {}))
    with Pool(8) as p:
        for r in p.imap(run, jobs):
            print(json.dumps(r), flush=True)
