"""Run the player in demo mode (training 0) with the rule-based policy and the player's own
screenshots, then report exceptions from the player log.

    python demo_check.py <player.exe> <out_dir> [decisions] [k=v,...]
"""
import sys, os
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE, OUT = sys.argv[1], os.path.abspath(sys.argv[2])
DECISIONS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
EXTRA = dict((k, float(v)) for k, v in (kv.split("=") for kv in sys.argv[4].split(","))) if len(sys.argv) > 4 and sys.argv[4] else {}
os.makedirs(OUT, exist_ok=True)
log = os.path.join(OUT, "Player.log")
params, eng = EnvironmentParametersChannel(), EngineConfigurationChannel()
for k, v in dict({"training": 0, "reference_policy": 2, "seed": 1234, "time_scale": 5}, **EXTRA).items():
    params.set_float_parameter(k, float(v))
env = UnityEnvironment(EXE, worker_id=90, no_graphics=False, side_channels=[params, eng], seed=1, timeout_wait=300,
                       additional_args=["-logFile", log, "-screenshotDir", OUT, "-screenshotEvery", "250",
                                        "-screen-width", "1280", "-screen-height", "720", "-screen-fullscreen", "0"])
env.reset()
name = list(env.behavior_specs)[0]
spec = env.behavior_specs[name]
for _ in range(DECISIONS):
    d, t = env.get_steps(name)
    if len(d) > 0:
        env.set_actions(name, spec.action_spec.empty_action(len(d)))
    env.step()
env.close()
text = open(log, encoding="utf8", errors="replace").read()
lines = text.splitlines()
bad = [i for i, l in enumerate(lines) if "Exception" in l or "NullReference" in l or "error" in l.lower()]
print("log lines", len(lines), "suspicious", len(bad))
for i in bad[:15]:
    print(lines[i][:200])
print("screenshots", sorted(f for f in os.listdir(OUT) if f.endswith(".png")))
