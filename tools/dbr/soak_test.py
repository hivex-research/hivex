"""Soak test: drive one player with random actions for many episodes and report progress, so a
hang or a slowdown shows up without a trainer in the loop.

    python soak_test.py <player.exe> <episodes> [k=v,...] [graphics 0/1] [log file]
"""
import sys, time
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE, EPISODES = sys.argv[1], int(sys.argv[2])
EXTRA = dict((k, float(v)) for k, v in (kv.split("=") for kv in sys.argv[3].split(","))) if len(sys.argv) > 3 and sys.argv[3] else {}
GRAPHICS = len(sys.argv) > 4 and sys.argv[4] == "1"
LOG = sys.argv[5] if len(sys.argv) > 5 else None
params, eng = EnvironmentParametersChannel(), EngineConfigurationChannel()
for k, v in EXTRA.items():
    params.set_float_parameter(k, v)
env = UnityEnvironment(EXE, worker_id=int(__import__("os").environ.get("SOAK_WORKER", "95")), no_graphics=not GRAPHICS, side_channels=[params, eng], seed=1, timeout_wait=120,
                       additional_args=["-logFile", LOG] if LOG else None)
eng.set_configuration_parameters(time_scale=20)
env.reset()
name = list(env.behavior_specs)[0]
spec = env.behavior_specs[name]
rng = np.random.default_rng(0)
done, t0, steps = 0, time.time(), 0
while done < EPISODES * 3:
    d, t = env.get_steps(name)
    if len(t) > 0:
        done += len(t)
        if done % 15 == 0:
            print(f"episodes {done // 3} decisions {steps} elapsed {time.time() - t0:.0f}s", flush=True)
    if len(d) > 0:
        n = len(d)
        env.set_actions(name, ActionTuple(continuous=rng.uniform(-1, 1, (n, 2)).astype(np.float32),
                                          discrete=(rng.random((n, 1)) < 0.1).astype(np.int32)))
    env.step()
    steps += 1
print("finished", done // 3, "episodes in", round(time.time() - t0), "s")
env.close()
