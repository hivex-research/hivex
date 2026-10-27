"""Same-seed check: drive two OPC players with the same seeded random actions and compare
returns and environment metrics episode by episode (reference_policy 0, i.e. the learning
agent's code path).

    python tools/opc/same_seed_check.py <player_a.exe> <player_b.exe> [episodes] [task]

Prints the per-episode returns of both players and whether they are identical to the last digit.
Metrics a player does not log (e.g. statistics added in a newer build) are ignored.
"""
import sys
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EPISODES = int(sys.argv[3]) if len(sys.argv) > 3 else 3
TASK = int(sys.argv[4]) if len(sys.argv) > 4 else 0


def run(exe, worker_id):
    params = EnvironmentParametersChannel(); stats = StatsSideChannel(); eng = EngineConfigurationChannel()
    params.set_float_parameter("task", TASK)
    params.set_float_parameter("seed", 4321)
    env = UnityEnvironment(exe, worker_id=worker_id, no_graphics=True, side_channels=[params, stats, eng], seed=1, timeout_wait=120)
    eng.set_configuration_parameters(time_scale=20)
    env.reset()
    name = list(env.behavior_specs)[0]
    spec = env.behavior_specs[name]
    rng = np.random.default_rng(0)
    ret, done, agg = {}, [], {}
    n_agents = None
    while n_agents is None or len(done) < EPISODES * n_agents:
        d, t = env.get_steps(name)
        if n_agents is None and len(d) > 0:
            n_agents = len(d)
        for a, r in zip(t.agent_id, t.reward):
            done.append(round(ret.pop(a, 0.0) + float(r), 6))
        for a, r in zip(d.agent_id, d.reward):
            ret[a] = ret.get(a, 0.0) + float(r)
        if len(d) > 0:
            disc = np.stack([rng.integers(0, b, len(d)) for b in spec.action_spec.discrete_branches], axis=1).astype(np.int32)
            env.set_actions(name, ActionTuple(discrete=disc))
        env.step()
        for k, v in stats.get_and_reset_stats().items():
            agg.setdefault(k.split("/")[-1], []).extend(round(x[0], 6) for x in v)
    env.close()
    return done, agg


if __name__ == "__main__":
    a_ret, a_stats = run(sys.argv[1], 60)
    b_ret, b_stats = run(sys.argv[2], 60)  # same port: the world seed includes a port offset
    print("returns A:", a_ret)
    print("returns B:", b_ret)
    common = sorted(set(a_stats) & set(b_stats))
    diffs = [k for k in common if a_stats[k] != b_stats[k]]
    print("returns identical:", a_ret == b_ret)
    print("metrics compared:", common)
    print("metrics differing:", diffs if diffs else "none")
    print("only in B:", sorted(set(b_stats) - set(a_stats)))
