How to work with the hivex registry:

```python
from mlagents_envs.registry import UnityEnvRegistry

registry = UnityEnvRegistry()
registry.register_from_yaml("hivex/environments/registry/hivex_registry.yaml")

environment_names = list(registry.keys())
for name in environment_names:
   print(name)

env = registry["WindFarm"].make()
env.reset()
for _ in range(10):
  env.step()
env.close()
```