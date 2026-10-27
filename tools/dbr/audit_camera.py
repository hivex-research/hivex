import sys, numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
env = UnityEnvironment(sys.argv[1], worker_id=int(sys.argv[3]), no_graphics=sys.argv[2] == "1", seed=1, timeout_wait=300)
env.reset(); name = list(env.behavior_specs)[0]
for i in range(30):
    d, t = env.get_steps(name)
    if len(d): env.set_actions(name, ActionTuple(continuous=np.tile([[1, 0.3, 0.5]], (len(d), 1)).astype(np.float32), discrete=np.zeros((len(d), 1), np.int32)))
    env.step()
d, t = env.get_steps(name)
v = d.obs[0]
print("no_graphics", sys.argv[2], "shape", v.shape, "min", v.min(), "max", v.max(), "unique", len(np.unique(v.round(3))))
env.close()
