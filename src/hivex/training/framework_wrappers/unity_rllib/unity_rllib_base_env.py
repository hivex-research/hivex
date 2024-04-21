from abc import ABC, abstractmethod
import numpy as np
import random
import time
from typing import Callable, Optional, Tuple, List
import random

# RLlib
from gymnasium.spaces import Box, Discrete, Tuple as TupleSpace
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.policy.policy import PolicySpec
from ray.rllib.utils.typing import MultiAgentDict, PolicyID, AgentID
from ray.rllib.policy.policy import PolicySpec
from ray.rllib.env.wrappers.unity3d_env import Unity3DEnv
from policies.hivex_ppo_torch_policy import HIVEXPPOTorchPolicy

# ML-Agents
from mlagents_envs.side_channel.side_channel import SideChannel
import mlagents_envs
from mlagents_envs.environment import UnityEnvironment


class GameNames:
    WindFarmControl = "WindFarmControl"
    WildfireResourcing = "WildfireResourcing"
    Reforestation = "Reforestation"
    OceanPlasticCollection = "OceanPlasticCollection"
    WildfireSuppression = "AerialWildfireSuppression"


class HivexBaseEnv(Unity3DEnv, ABC):
    def __init__(
        self,
        run_config,
        file_name: str = None,
        port: Optional[int] = None,
        seed: int = 0,
        timeout_wait: int = 300,
        episode_horizon: int = 3000,
        stop_time_steps: int = 2000000,
        side_channel: List[SideChannel] = None,
        no_graphics: bool = None,
        NN_only: bool = None,
        agent_interpreter_object: object = None,
        task_decay: int = 500,
    ):
        if no_graphics == None:
            self.NN_only = run_config["NN_only"]
        else:
            self.NN_only = NN_only
        if no_graphics == None:
            self.no_graphics = run_config["no_graphics"]
        else:
            self.no_graphics = no_graphics

        self.stats_channel = side_channel[1]
        self.human_intervention_channel = side_channel[2]

        self.agent_interpreter_object = agent_interpreter_object
        self.task_decay = task_decay

        # Create event Interpreter
        model = run_config["model"]
        stop_sequence = run_config["stop_sequence"]
        shot = run_config["shot"]
        self.agent_interpreter = self.agent_interpreter_object(
            name=run_config["name"], model=model, stop_sequence=stop_sequence, shot=shot
        )

        self.decay = run_config["decay"]

        # Skip env checking as the nature of the agent IDs depends on the game
        # running in the connected Unity editor.
        self._skip_env_checking = True

        MultiAgentEnv.__init__(self)

        if file_name is None:
            print(
                "No game binary provided, will use a running Unity editor "
                "instead.\nMake sure you are pressing the Play (|>) button in "
                "your editor to start."
            )

        # Try connecting to the Unity3D game instance. If a port is blocked
        port_ = None
        while True:
            # Sleep for random time to allow for concurrent startup of many
            # environments (num_workers >> 1). Otherwise, would lead to port
            # conflicts sometimes.
            if port_ is not None:
                time.sleep(random.randint(1, 10))
            port_ = port or (
                self._BASE_PORT_ENVIRONMENT if file_name else self._BASE_PORT_EDITOR
            )
            # cache the worker_id and
            # increase it for the next environment
            worker_id_ = Unity3DEnv._WORKER_ID if file_name else 0
            Unity3DEnv._WORKER_ID += 1
            try:
                self.unity_env = UnityEnvironment(
                    file_name=file_name,
                    worker_id=worker_id_,
                    base_port=port_,
                    seed=seed,
                    no_graphics=self.no_graphics,
                    timeout_wait=timeout_wait,
                    side_channels=side_channel,
                )

                print("Created UnityEnvironment for port {}".format(port_ + worker_id_))
            except mlagents_envs.exception.UnityWorkerInUseException:
                pass
            else:
                break

        # LLM vs NN
        self.get_LLM_task_threshold = 1.0

        # ML-Agents API version.
        self.api_version = self.unity_env.API_VERSION.split(".")
        self.api_version = [int(s) for s in self.api_version]

        # Reset entire env every this number of step calls.
        self.episode_horizon = episode_horizon
        self.stop_time_steps = stop_time_steps
        # Keep track of how many times we have called `step` so far.
        self.episode_timesteps = 0
        self.total_time_steps = 0

        self.task_count = 0
        self.total_task_count = 0

        # self agent tracker: is agent following LLM instructions or receives actions from NN
        self.unity_env.reset()
        self.behavior_name = list(self.unity_env.behavior_specs)[0]
        agent_ids = list(self.unity_env.get_steps(self.behavior_name)[0].keys())
        self.all_agent_keys = [
            f"{self.behavior_name}_{agent_id}" for agent_id in agent_ids
        ]

        print(f"AGENT COUNT: {len(self.all_agent_keys)}")

        self.agent_policy_state = {}
        for agent_id in self.all_agent_keys:
            self.agent_policy_state[agent_id] = {
                "following": "NN",
                "task_decay": self.task_decay,
                "tasks": [],
            }

        print("###################################################################")
        print("####################### ENVIRONMENT CREATED #######################")
        print("###################################################################")

    @abstractmethod
    def step(
        self, action_dict: MultiAgentDict
    ) -> Tuple[
        MultiAgentDict, MultiAgentDict, MultiAgentDict, MultiAgentDict, MultiAgentDict
    ]:
        """Abstract method to be implemented by subclasses to perform an action in the environment."""
        pass

    def reset(
        self, *, seed=None, options=None
    ) -> Tuple[MultiAgentDict, MultiAgentDict]:

        print("-------------------------------------------------------------------")
        print("####################### RESET #####################################")
        print("-------------------------------------------------------------------")

        """Resets the entire Unity3D scene (a single multi-agent episode)."""
        self.episode_timesteps = 0
        self.task_count = 0
        self.unity_env.reset()

        if self.NN_only == False:
            self.agent_interpreter.reset()

        # infos = {}
        for agent_id in self.all_agent_keys:
            self.agent_policy_state[agent_id] = {
                "following": "NN",
                "task_decay": self.task_decay,
                "tasks": [],
            }

            # infos[agent_id] = {"NN": (0, 0)}

        obs, _, _, _, infos = self._get_step_results()
        return obs, infos

    # override
    def _get_step_results(self):
        """Collects those agents' obs/rewards that have to act in next `step`.

        Returns:
            Tuple:
                obs: Multi-agent observation dict.
                    Only those observations for which to get new actions are
                    returned.
                rewards: Rewards dict matching `obs`.
                dones: Done dict with only an __all__ multi-agent entry in it.
                    __all__=True, if episode is done for all agents.
                infos: An (empty) info dict.
        """
        obs = {}
        rewards = {}
        infos = {}

        # for behavior_name in self.unity_env.behavior_specs:
        decision_steps, terminal_steps = self.unity_env.get_steps(self.behavior_name)
        # ({'__all__': True, 'Agent?team=0_0': True, 'Agent?team=0_1': True, 'Agent?team=0_2': True},)
        # dones = dict({"__all__": False})
        for agent_id, idx in decision_steps.agent_id_to_index.items():
            key = self.behavior_name + "_{}".format(agent_id)
            # dones[key] = False
            os = tuple(o[idx] for o in decision_steps.obs)
            os = os[0] if len(os) == 1 else os
            obs[key] = os
            rewards[key] = decision_steps.reward[idx] + decision_steps.group_reward[idx]

        for agent_id, idx in terminal_steps.agent_id_to_index.items():
            key = self.behavior_name + "_{}".format(agent_id)
            # dones[key] = True
            # Only overwrite rewards (last reward in episode), b/c obs
            # here is the last obs (which doesn't matter anyways).
            # Unless key does not exist in obs.
            if key not in obs:
                os = tuple(o[idx] for o in terminal_steps.obs)
                os = os[0] if len(os) == 1 else os
                obs[key] = os
            rewards[key] = terminal_steps.reward[idx] + terminal_steps.group_reward[idx]

        if len(terminal_steps.interrupted) > 0:
            dones = dict(
                {"__all__": True},
                **{agent_id: True for agent_id in self.all_agent_keys},
            )
            print(
                f"total steps taken: {self.total_time_steps} - last episode total steps taken: {self.episode_timesteps} - {len(terminal_steps.interrupted)}/{len(self.all_agent_keys)} agents done"
            )
        else:
            dones = dict(
                {"__all__": False},
                **{agent_id: False for agent_id in self.all_agent_keys},
            )

        # Only use dones if all agents are done, then we should do a reset.
        return obs, rewards, dones, dones, infos

    # override
    @staticmethod
    def get_policy_configs_for_game(
        game_name: str,
    ) -> Tuple[dict, Callable[[AgentID], PolicyID]]:
        # The RLlib server must know about the Spaces that the Client will be
        # using inside Unity3D, up-front.
        obs_spaces = {
            "WindFarmControl": None,
            "WildfireResourcing": None,
            "Reforestation": None,
            "OceanPlasticCollection": None,
            "AerialWildfireSuppression": TupleSpace(
                [
                    Box(float("-inf"), float("inf"), (42, 42, 3)),
                    Box(float("-inf"), float("inf"), (11,), dtype=np.float32),
                ]
            ),
        }
        action_spaces = {
            "WindFarmControl": None,
            "WildfireResourcing": None,
            "Reforestation": None,
            "OceanPlasticCollection": None,
            "AerialWildfireSuppression": TupleSpace(
                [
                    Box(float(-1), float(1), (1,), dtype=np.float32),
                    TupleSpace([Discrete(2)]),
                ]
            ),
        }

        policies = {
            game_name: PolicySpec(
                policy_class=HIVEXPPOTorchPolicy,
                observation_space=obs_spaces[game_name],
                action_space=action_spaces[game_name],
            ),
        }

        def policy_mapping_fn(agent_id, episode, worker, **kwargs):
            return game_name

        return policies, policy_mapping_fn

    def remap(value, from1, to1, from2, to2):
        return (value - from1) / (to1 - from1) * (to2 - from2) + from2
