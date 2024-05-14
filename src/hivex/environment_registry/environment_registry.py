from mlagents_envs.registry import UnityEnvRegistry


class HivexEnvironmentRegistry:
    def __init__(self) -> None:
        self.registry = UnityEnvRegistry()
        # TODO:
        # this needs to be replaced with path to environments in hivex-environments repository
        self.registry.register_from_yaml(
            "src/hivex/environment_registry/hivex_environment_registry.yaml"
        )

    def make_env(self, environment_tag: str):
        return self.registry[environment_tag].make()

    def get_env_tags(self):
        return list(self.registry.keys())
