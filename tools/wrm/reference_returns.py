"""Reference returns of the reworked WRM player (built-in policies behind `reference_policy`).

    python reference_returns.py <player.exe> <task> <level> <policy> [episodes] [worker_id] [k=v,...]

policy: noop | random | rule (reference_policy 3 / 1 / 2 inside Unity; the Python side sends zeros)
Prints one JSON line: return per agent-episode (mean, sd, per-episode team means), env stats means.
"""
import sys, json, os
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE, TASK, LEVEL, POL = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
EPISODES = int(sys.argv[5]) if len(sys.argv) > 5 else 8
WID = int(sys.argv[6]) if len(sys.argv) > 6 else 0
EXTRA = dict(kv.split("=") for kv in sys.argv[7].split(",")) if len(sys.argv) > 7 and sys.argv[7] else {}
REF = {"noop": 3, "random": 1, "rule": 2}[POL]

params, stats, eng = EnvironmentParametersChannel(), StatsSideChannel(), EngineConfigurationChannel()
params.set_float_parameter("task", TASK)
params.set_float_parameter("terrain_elevation", LEVEL)
params.set_float_parameter("reference_policy", REF)
params.set_float_parameter("seed", float(EXTRA.pop("seed", 1234)))
for k, v in EXTRA.items():
    params.set_float_parameter(k, float(v))
LOG = os.environ.get("WRM_LOG")
ARGS = (["-logFile", LOG] if LOG else []) + os.environ.get("WRM_ARGS", "").split()
env = UnityEnvironment(EXE, worker_id=WID, no_graphics=os.environ.get("WRM_GFX") != "1", side_channels=[params, stats, eng],
                       seed=1, timeout_wait=300, additional_args=ARGS or None)
eng.set_configuration_parameters(time_scale=float(os.environ.get("WRM_TS", 20)))
env.reset()
name = list(env.behavior_specs)[0]
spec = env.behavior_specs[name]
nb = len(spec.action_spec.discrete_branches)

ret, length = {}, {}
done_returns, done_lengths, agg = [], [], {}
steps = 0
while len(done_returns) < EPISODES * 9 and steps < 320 * (EPISODES + 1):
    d, t = env.get_steps(name)
    for a, r in zip(t.agent_id, t.reward):
        done_returns.append(ret.pop(a, 0.0) + r)
        done_lengths.append(length.pop(a, 0) + 1)
    for a, r in zip(d.agent_id, d.reward):
        ret[a] = ret.get(a, 0.0) + r
        length[a] = length.get(a, 0) + 1
    if len(d) > 0:
        env.set_actions(name, ActionTuple(discrete=np.zeros((len(d), nb), np.int32)))
    env.step()
    steps += 1
    for k, v in stats.get_and_reset_stats().items():
        agg.setdefault(k, []).extend(x[0] for x in v)
env.close()
r = np.array(done_returns)
ep = r[: len(r) // 9 * 9].reshape(-1, 9).mean(1) if len(r) >= 9 else r
out = {"task": TASK, "level": LEVEL, "policy": POL, "extra": EXTRA,
       "return": round(float(r.mean()), 3), "return_sd": round(float(r.std()), 3),
       "episode_means": [round(float(x), 2) for x in ep], "n": len(r),
       "lengths": sorted(set(done_lengths)), "obs": [o.shape for o in spec.observation_specs],
       "branches": list(spec.action_spec.discrete_branches)}
out.update({k.split("/")[-1]: round(float(np.mean(v)), 3) for k, v in agg.items()})
print(json.dumps(out))
