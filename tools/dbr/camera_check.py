"""Save the drones' map-camera observations as PNGs (graphics on, rule-based policy).

    python camera_check.py <player.exe> <out_dir> [k=v,...] [worker_id]

Writes <out_dir>/cam_step<decision>_drone<i>.png (32x32 upscaled x8) at a few decisions and prints
per-image statistics (distinct values, mean per channel), so a blank or constant image is obvious.
"""
import sys, os, json
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

EXE, OUT = sys.argv[1], sys.argv[2]
EXTRA = dict((k, float(v)) for k, v in (kv.split("=") for kv in sys.argv[3].split(","))) if len(sys.argv) > 3 and sys.argv[3] else {}
WID = int(sys.argv[4]) if len(sys.argv) > 4 else 80
SAVE_AT = {1, 20, 60, 120, 250}
os.makedirs(OUT, exist_ok=True)

params, eng = EnvironmentParametersChannel(), EngineConfigurationChannel()
params.set_float_parameter("reference_policy", 2)
params.set_float_parameter("seed", 1234)
for k, v in EXTRA.items():
    params.set_float_parameter(k, v)
log = os.environ.get("DBR_LOGFILE")  # optional player log, e.g. to read the private-map check
env = UnityEnvironment(EXE, worker_id=WID, no_graphics=False, side_channels=[params, eng], seed=1, timeout_wait=300,
                       additional_args=(["-logFile", log] if log else []) + os.environ.get("DBR_PLAYER_ARGS", "").split())
eng.set_configuration_parameters(time_scale=20, width=320, height=240)
env.reset()
name = list(env.behavior_specs)[0]
spec = env.behavior_specs[name]
print("observation specs", [o.shape for o in spec.observation_specs])


def save_png(path, img):
    """img: HxWx3 float in [0,1]; nearest-neighbour upscale x8, written with a minimal PNG encoder."""
    import zlib, struct
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8).repeat(8, 0).repeat(8, 1)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


for k in range(max(SAVE_AT) + 1):
    d, t = env.get_steps(name)
    if k in SAVE_AT and len(d) > 0:
        vis = [o for o in d.obs if o.ndim == 4]
        if not vis:
            print("no visual observation"); break
        for i, aid in enumerate(d.agent_id):
            img = vis[0][i]
            save_png(os.path.join(OUT, f"cam_step{k:03d}_drone{aid}.png"), img)
            print(json.dumps({"decision": k, "drone": int(aid), "distinct": int(len(np.unique(img.round(3)))),
                              "mean_rgb": [round(float(x), 3) for x in img.reshape(-1, 3).mean(0)]}))
    if len(d) > 0:
        env.set_actions(name, spec.action_spec.empty_action(len(d)))
    env.step()
env.close()
