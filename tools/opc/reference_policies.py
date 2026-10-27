"""Ocean Plastic Collection reference returns: no-op, random and rule-based (greedy) policies
built into the player (env param reference_policy 0/1/2), driven with empty actions.

    python tools/opc/reference_policies.py <player.exe> [episodes] [agent_count ...] [tasks=0,2] [param=value ...]

Integer arguments are vessel counts; `tasks=` and `policies=` (noop,random,greedy) restrict the
jobs; any other key=value is passed
to the player as an environment parameter (e.g. spawn_spread=40 for the held-out spawn).

Prints one JSON line per task, policy and agent count with the mean return per vessel and
the environment metrics the player logs at the end of every episode.
"""
import sys, json, itertools
import numpy as np
from multiprocessing import Pool
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE = sys.argv[1]
EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 8
AGENT_COUNTS = [int(a) for a in sys.argv[3:] if "=" not in a] or [3]
_KV = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
TASKS = [int(t) for t in _KV.pop("tasks").split(",")] if "tasks" in _KV else list(range(4))
_ALL_POLICIES = {"noop": 0, "random": 1, "greedy": 2}
POLICIES = {k: _ALL_POLICIES[k] for k in _KV.pop("policies").split(",")} if "policies" in _KV else _ALL_POLICIES
EXTRA = {k: float(v) for k, v in _KV.items()}
HORIZON = {0: 2000, 1: 500, 2: 2000, 3: 500}


def run(args):
    wid, task, pol, agent_count, extra = args
    params = EnvironmentParametersChannel(); stats = StatsSideChannel(); eng = EngineConfigurationChannel()
    params.set_float_parameter("task", task)
    params.set_float_parameter("agent_count", agent_count)
    params.set_float_parameter("reference_policy", POLICIES[pol])
    params.set_float_parameter("seed", 1234)
    for k, v in extra.items():
        params.set_float_parameter(k, v)
    env = UnityEnvironment(EXE, worker_id=wid, no_graphics=True, side_channels=[params, stats, eng], seed=1, timeout_wait=120)
    eng.set_configuration_parameters(time_scale=20)
    env.reset()
    name = list(env.behavior_specs)[0]
    ret, done_returns, steps, agg = {}, [], 0, {}
    n_agents = None
    max_steps = (HORIZON[task] + 50) * EPISODES
    while (n_agents is None or len(done_returns) < EPISODES * n_agents) and steps < max_steps:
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
    obs = [s.shape for s in env.behavior_specs[name].observation_specs]
    env.close()
    out = {"task": task, "policy": pol, "agent_count": agent_count, "extra": extra,
           "return": float(np.mean(done_returns)) if done_returns else None,
           "return_std": float(np.std(done_returns)) if done_returns else None,
           "n": len(done_returns), "steps": steps, "obs": obs}
    out.update({k.split("/")[-1]: round(float(np.mean(v)), 4) for k, v in agg.items() if k.startswith("OceanPlasticCollection")})
    return out


if __name__ == "__main__":
    jobs = []
    for i, (task, pol, count) in enumerate(itertools.product(TASKS, POLICIES, AGENT_COUNTS)):
        jobs.append((i + 40, task, pol, count, dict(EXTRA)))
    with Pool(6) as p:
        for r in p.imap(run, jobs):
            print(json.dumps(r), flush=True)
