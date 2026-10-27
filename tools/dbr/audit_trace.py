"""Probe the published Drone-Based Reforestation player with simple policies.

    python dbr_probe.py <player.exe> <task> <policy> [episodes] [worker_id] [extra k=v,...]

policy: noop | random | hop<k> (climb 4 decisions, forward k decisions, drop, reverse k, descend 10)
Prints one JSON line: mean/sd return per agent-episode, episode lengths, env stats means.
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
env = UnityEnvironment(EXE, worker_id=WID, no_graphics=True, side_channels=[params, stats, eng], seed=1, timeout_wait=300)
eng.set_configuration_parameters(time_scale=20)
env.reset()
name = list(env.behavior_specs)[0]
spec = env.behavior_specs[name]
rng = np.random.default_rng(0)

ret, length, phase = {}, {}, {}
done_returns, done_lengths, agg, first_obs = [], [], {}, None
K = int(POL[3:]) if POL.startswith("hop") else 0
PLAN = [("climb", 4), ("out", K), ("drop", 1), ("back", K), ("down", 10)]


def act(a):
    """Scripted hop policy: (forward, rotate, up), drop."""
    i, n = phase.get(a, (0, 0))
    stage, dur = PLAN[i]
    c = {"climb": (0, 0, 1), "out": (1, 0, 0), "drop": (0, 0, 0), "back": (-1, 0, 0), "down": (0, 0, -1)}[stage]
    d = 1 if stage == "drop" else 0
    n += 1
    if n >= dur:
        i, n = (i + 1) % len(PLAN), 0
        if i == 0:
            i = 1  # after the first cycle, skip the climb
    phase[a] = (i, n)
    return c, d


decisions = 0
trace = []
while len(done_returns) < EPISODES * 3 and decisions < 450 * (EPISODES + 1):
    d, t = env.get_steps(name)
    for a, r in zip(t.agent_id, t.reward):
        done_returns.append(ret.pop(a, 0.0) + r)
        done_lengths.append(length.pop(a, 0) + 1)
        phase.pop(a, None)
    for a, r in zip(d.agent_id, d.reward):
        ret[a] = ret.get(a, 0.0) + r
        length[a] = length.get(a, 0) + 1
    if len(d) > 0 and 0 in list(d.agent_id):
        v = [o for o in d.obs if o.ndim == 2][0][list(d.agent_id).index(0)][10:]
        trace.append([decisions] + [round(float(x), 3) for x in v] + [round(ret.get(0, 0), 2)])
    if first_obs is None and len(d) > 0:
        first_obs = [o[0].round(3).tolist() for o in d.obs if o.ndim == 2]
    if len(d) > 0:
        n = len(d)
        if POL == "noop":
            cont, disc = np.zeros((n, 3), np.float32), np.zeros((n, 1), np.int32)
        elif POL == "random":
            cont = rng.uniform(-1, 1, (n, 3)).astype(np.float32)
            disc = rng.integers(0, 2, (n, 1)).astype(np.int32)
        else:
            out = [act(a) for a in d.agent_id]
            cont = np.array([o[0] for o in out], np.float32)
            disc = np.array([[o[1]] for o in out], np.int32)
        env.set_actions(name, ActionTuple(continuous=cont, discrete=disc))
    env.step()
    decisions += 1
    for k, v in stats.get_and_reset_stats().items():
        agg.setdefault(k, []).extend(x[0] for x in v)
env.close()
out = {"task": TASK, "policy": POL, "extra": EXTRA,
       "return": round(float(np.mean(done_returns)), 3) if done_returns else None,
       "return_sd": round(float(np.std(done_returns)), 3) if done_returns else None,
       "returns": [round(x, 2) for x in done_returns],
       "decisions_per_episode": done_lengths, "obs_shapes": [o.shape for o in spec.observation_specs]}
out.update({k.split("/")[-1]: [round(float(np.mean(v)), 3), len(v)] for k, v in agg.items()})
out["first_vector_obs"] = first_obs
print(json.dumps(out))
json.dump(trace, open("dbr_trace.json", "w"))
