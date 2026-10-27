"""Soak test: many short episodes (reset-heavy) with the built-in random policy; prints progress.
Watch the player's private memory from outside (it must stay flat).

    python soak_test.py <player.exe> <episodes> [k=v,...]
"""
import sys, time, os
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE, EPISODES = sys.argv[1], int(sys.argv[2])
EXTRA = dict((k, float(v)) for k, v in (kv.split("=") for kv in sys.argv[3].split(","))) if len(sys.argv) > 3 and sys.argv[3] else {}
params, eng = EnvironmentParametersChannel(), EngineConfigurationChannel()
for k, v in EXTRA.items():
    params.set_float_parameter(k, v)
env = UnityEnvironment(EXE, worker_id=int(os.environ.get("SOAK_WORKER", "95")), no_graphics=True,
                       side_channels=[params, eng], seed=1, timeout_wait=120)
eng.set_configuration_parameters(time_scale=100)
env.reset()
name = list(env.behavior_specs)[0]
nb = len(env.behavior_specs[name].action_spec.discrete_branches)
done, t0, steps = 0, time.time(), 0
while done < EPISODES * 9:
    d, t = env.get_steps(name)
    if len(t) > 0:
        done += len(t)
        if (done // 9) % 100 == 0 and len(t) == 9:
            print(f"episodes {done // 9} decisions {steps} elapsed {time.time() - t0:.0f}s", flush=True)
    if len(d) > 0:
        env.set_actions(name, ActionTuple(discrete=np.zeros((len(d), nb), np.int32)))
    env.step()
    steps += 1
print("finished", done // 9, "episodes in", round(time.time() - t0), "s", flush=True)
env.close()
