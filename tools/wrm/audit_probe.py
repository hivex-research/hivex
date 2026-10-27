"""Probe the published Wildfire Resource Management player with simple policies.

    python audit_probe.py <player.exe> <task> <policy> [episodes] [worker_id] [extra k=v,...]

policy: noop | random | self (always add to own tower) | spread (add to self and all 3 neighbours)
Prints one JSON line: return per agent-episode, episode lengths, env stats means.
"""
import sys, json
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE, TASK, POL = sys.argv[1], int(sys.argv[2]), sys.argv[3]
EPISODES = int(sys.argv[4]) if len(sys.argv) > 4 else 3
WID = int(sys.argv[5]) if len(sys.argv) > 5 else 0
EXTRA = dict(kv.split("=") for kv in sys.argv[6].split(",")) if len(sys.argv) > 6 and sys.argv[6] else {}

params, stats, eng = EnvironmentParametersChannel(), StatsSideChannel(), EngineConfigurationChannel()
params.set_float_parameter("task", TASK)
for k, v in EXTRA.items():
    params.set_float_parameter(k, float(v))
import os
LOG = os.environ.get("WRM_LOG")
env = UnityEnvironment(EXE, worker_id=WID, no_graphics=True, side_channels=[params, stats, eng], seed=1, timeout_wait=300, additional_args=["-logFile", LOG] if LOG else None)
eng.set_configuration_parameters(time_scale=20)
env.reset()
name = list(env.behavior_specs)[0]
spec = env.behavior_specs[name]
nb = len(spec.action_spec.discrete_branches)
rng = np.random.default_rng(0)

ret, length, step_rewards = {}, {}, []
done_returns, done_lengths, agg, obs_log = [], [], {}, []
decisions = 0
while len(done_returns) < EPISODES * 9 and decisions < 520 * (EPISODES + 1):
    d, t = env.get_steps(name)
    for a, r in zip(t.agent_id, t.reward):
        done_returns.append(ret.pop(a, 0.0) + r)
        done_lengths.append(length.pop(a, 0) + 1)
    for a, r in zip(d.agent_id, d.reward):
        ret[a] = ret.get(a, 0.0) + r
        length[a] = length.get(a, 0) + 1
        step_rewards.append(float(r))
    if len(d) > 0:
        if decisions % 25 == 0:
            obs_log.append(d.obs[0][0].round(3).tolist())
        n = len(d)
        if POL == "noop":
            disc = np.zeros((n, nb), np.int32)
        elif POL == "random":
            disc = rng.integers(0, 3, (n, nb)).astype(np.int32)
        elif POL == "self":
            disc = np.zeros((n, nb), np.int32); disc[:, 0] = 1
        elif POL == "spread":
            disc = np.ones((n, nb), np.int32)
        env.set_actions(name, ActionTuple(discrete=disc))
    env.step()
    decisions += 1
    for k, v in stats.get_and_reset_stats().items():
        agg.setdefault(k, []).extend(x[0] for x in v)
env.close()
sr = np.array(step_rewards)
out = {"task": TASK, "policy": POL, "extra": EXTRA,
       "return": round(float(np.mean(done_returns)), 3) if done_returns else None,
       "return_sd": round(float(np.std(done_returns)), 3) if done_returns else None,
       "return_min_max": [round(float(np.min(done_returns)), 2), round(float(np.max(done_returns)), 2)] if done_returns else None,
       "step_reward_mean_max": [round(float(sr.mean()), 4), round(float(sr.max()), 4)],
       "decisions_per_episode": sorted(set(done_lengths)), "n_agent_episodes": len(done_returns),
       "obs_shapes": [o.shape for o in spec.observation_specs], "branches": list(spec.action_spec.discrete_branches)}
out.update({k.split("/")[-1]: [round(float(np.mean(v)), 3), len(v)] for k, v in agg.items()})
out["obs_samples"] = obs_log[:6]
print(json.dumps(out))
