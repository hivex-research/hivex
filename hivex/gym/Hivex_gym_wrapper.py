# Copyright 2022 The HiveX Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# Based on the ml-agents gym-unity wrapper:
# https://github.com/Unity-Technologies/ml-agents/blob/main/gym-unity/gym_unity/envs/__init__.py
"""HiveX UnityEnvironment to gym wrapper."""

import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union

# import gym
from gym import error, Env, spaces, Space
from mlagents_envs.base_env import ActionTuple, BaseEnv, DecisionSteps, TerminalSteps
from mlagents_envs import logging_util

from hivex.utils.Hivex_wrapper_utils import ActionFlattener


logger = logging_util.get_logger(__name__)
logging_util.set_log_level(logging_util.INFO)
"""Logger."""

GymStepResult = Tuple[np.ndarray, float, bool, Dict]
"""Gym step result shape."""


class HivexUnityGymException(error.Error):
    """
    Any error related to the gym wrapper of ml-agents.
    """

    pass


class HivexGymWrapper(Env):
    """UnityEnvironment to gym wrapper class."""

    def __init__(
        self,
        unity_env: BaseEnv,
        uint8_visual: bool = False,
        flatten_branched: bool = False,
        allow_multiple_obs: bool = False,
        action_space_seed: Optional[int] = 0,
    ):
        """Construct a HivexGymWrapper environment.

        Attributes:
            unity_env: The Unity BaseEnv to be wrapped in the gym. Will be closed when the UnityToGymWrapper closes.
            uint8_visual: Return visual observations as uint8 (0-255) matrices instead of float (0.0-1.0).
            flatten_branched: If True, turn branched discrete action spaces into a Discrete space rather than MultiDiscrete.
            allow_multiple_obs: If True, return a list of np.ndarrays as observations with the first elements containing the visual observations and the last element containing the array of vector observations. If False, returns a single np.ndarray containing either only a single visual observation or the array of vector observations.
            action_space_seed: If non-None, will be used to set the random seed on created gym.Space instances.
        Raises:
            HivexUnityGymException: If the environment spec(s) not existing.
            HivexUnityGymException: If there are no observations provided by the environment.
        """
        self._env = unity_env
        """Unity environment."""

        # Take a single step so that the brain information will be sent over
        if not self._env.behavior_specs:
            self._env.step()
            """Step the environment once to get specs."""

        self.visual_obs = None
        """Visual observations."""

        # Save the step result from the last time all Agents requested decisions.
        self._previous_decision_step: DecisionSteps = None
        """Initial non-terminal decision step."""
        self._flattener = None
        """Observation branch flattener."""
        self._allow_multiple_obs = allow_multiple_obs
        """Allow multiple observations."""

        # Check brain configuration
        if len(self._env.behavior_specs) != 1:
            raise HivexUnityGymException(
                "There can only be one behavior in a UnityEnvironment "
                "if it is wrapped in a gym."
            )

        self.name = list(self._env.behavior_specs.keys())[0]
        """Behavior name."""
        self.group_spec = self._env.behavior_specs[self.name]
        """Environment specs."""

        if self._get_n_vis_obs() == 0 and self._get_vec_obs_size() == 0:
            raise HivexUnityGymException(
                "There are no observations provided by the environment."
            )

        if not self._get_n_vis_obs() >= 1 and uint8_visual:
            logger.warning(
                "uint8_visual was set to true, but visual observations are not in use. "
                "This setting will not have any effect."
            )
        else:
            self.uint8_visual = uint8_visual
            """Integer based visual observations."""
        if (
            self._get_n_vis_obs() + self._get_vec_obs_size() >= 2
            and not self._allow_multiple_obs
        ):
            logger.warning(
                "The environment contains multiple observations. "
                "You must define allow_multiple_obs=True to receive them all. "
                "Otherwise, only the first visual observation (or vector observation if"
                "there are no visual observations) will be provided in the observation."
            )

        # Check for number of agents in scene.
        self._env.reset()
        decision_steps, _ = self._env.get_steps(self.name)
        """Next non-terminal step(s)."""
        self.n_agents = len(decision_steps)
        """Number of agent(s)."""
        self._previous_decision_step = decision_steps
        """Current steps."""

        # Set action spaces
        # Set discrete action space
        if self.group_spec.action_spec.is_discrete():
            self.action_size = self.group_spec.action_spec.discrete_size
            """Discrete action space size."""
            branches = self.group_spec.action_spec.discrete_branches
            """Discrete action branches."""
            if self.group_spec.action_spec.discrete_size == 1:
                self._action_space = [
                    spaces.Discrete(branches[0]) for i in range(self.n_agents)
                ]
                """Discrete action space."""
            else:
                if flatten_branched:
                    self._flattener = ActionFlattener(branches)
                    """Action branch flattener."""
                    self._action_space = [
                        self._flattener.action_space for i in range(self.n_agents)
                    ]
                    """Flattened continous action space."""
                else:
                    self._action_space = [
                        spaces.MultiDiscrete(branches) for i in range(self.n_agents)
                    ]
                    """Continous action space."""

        # Set continous action space
        # TODO test with continous actions
        elif self.group_spec.action_spec.is_continuous():
            if flatten_branched:
                logger.warning(
                    "The environment has a non-discrete action space. It will "
                    "not be flattened."
                )
            self.action_size = self.group_spec.action_spec.continuous_size
            """Total action space size."""
            high = np.array([1] * self.group_spec.action_spec.continuous_size)
            self._action_space = spaces.Box(-high, high, dtype=np.float32)
            """Action space."""
        else:
            raise HivexUnityGymException(
                "The gym wrapper does not provide explicit support for both discrete "
                "and continuous actions."
            )

        # Set actions at random with seed
        if action_space_seed is not None:
            [
                self._action_space[i].seed(action_space_seed)
                for i in range(self.n_agents)
            ]

        # Set observations space
        list_spaces: List[Space] = []
        shapes = self._get_vis_obs_shape()
        for shape in shapes:
            if uint8_visual:
                list_spaces.append(spaces.Box(0, 255, dtype=np.uint8, shape=shape))
            else:
                list_spaces.append(spaces.Box(0, 1, dtype=np.float32, shape=shape))
        if self._get_vec_obs_size() > 0:
            # vector observation is last
            high = np.array([np.inf] * self._get_vec_obs_size())
            list_spaces = [
                spaces.Box(-high, high, dtype=np.float32) for i in range(self.n_agents)
            ]
        if self._allow_multiple_obs:
            self._observation_space = [
                spaces.Tuple(list_spaces) for i in range(self.n_agents)
            ]
            """Multi-Observation space."""
        else:
            self._observation_space = list_spaces
            """Single-Observation space."""

    def reset(self) -> Union[List[np.ndarray], np.ndarray]:
        """Resets the state of the environment and returns an initial observation.

        Returns:
            observation (np.ndarray/list(np.ndarray)): The initial observation of the space.
        """
        # Reset unity environment
        self._env.reset()
        # Non-terminal step(s).
        decision_step, _ = self._env.get_steps(self.name)
        # Step environment
        res: GymStepResult = self._single_step(decision_step)
        return res[0]

    def step(self, action: List[Any]) -> GymStepResult:
        """Run one timestep of the environment's dynamics. Accepts an action and returns a tuple (observation, reward, done, info).

        Accepts an action and returns a tuple (observation, reward, done, info).

        Args:
            action (list(object)): An action provided by the environment.
        Returns:
            observation (object/list(object)): Agent's observation of the current environment.
            reward (float/list(float)) : Amount of reward returned after previous action.
            done (bool/list(bool)): Whether the episode has ended.
            info (dict): Contains auxiliary diagnostic information.
        """

        if self.game_over:
            raise HivexUnityGymException(
                "You are calling 'step()' even though this environment has already "
                "returned done = True. You must always call 'reset()' once you "
                "receive 'done = True'."
            )
        if self._flattener is not None:
            # Translate action into list
            action = self._flattener.lookup_action(action)

        action = np.array(action).reshape((len(action), self.action_size))

        # Construct an `ActionTuple` as this is the action format for the `UnityEnvironment` environment.
        action_tuple = ActionTuple()
        if self.group_spec.action_spec.is_continuous():
            action_tuple.add_continuous(action)
        else:
            action_tuple.add_discrete(action)

        # Set action(s)
        self._env.set_actions(self.name, action_tuple)
        # Step environment with new action(s)
        self._env.step()
        # Return new state(s)
        decision_step, terminal_step = self._env.get_steps(self.name)

        # Check for termination.
        if len(terminal_step) != 0:
            # The agent is done
            self.game_over = True
            return self._single_step(terminal_step)
        else:
            return self._single_step(decision_step)

    def _single_step(self, info: Union[DecisionSteps, TerminalSteps]) -> GymStepResult:
        """Performs a single step.

        Accepts an info and returns a tuple (observation, reward, done, info).

        Args:
            info (list(object)): Current step info tuple provided by the environment.
        Returns:
            A `GymStepResult` namedtuple containing:
            observation (object/list(object)): Agent's observation of the current environment.
            reward (float/list(float)) : Amount of reward returned after previous action.
            done (bool/list(bool)): Whether the episode has ended.
            info (dict): Contains auxiliary diagnostic information.
        """

        if self._allow_multiple_obs:
            # Check for visual observations
            visual_obs = self._get_vis_obs_list(info)
            visual_obs_list = []
            for obs in visual_obs:
                visual_obs_list.append(self._preprocess_single(obs[0]))
            default_observation = visual_obs_list
            # Add vector based observations
            if self._get_vec_obs_size() >= 1:
                default_observation.append(self._get_vector_obs(info)[0, :])
        else:
            if self._get_n_vis_obs() >= 1:
                # visual observations
                visual_obs = self._get_vis_obs_list(info)
                default_observation = self._preprocess_single(visual_obs[0][0])
            else:
                # vector observations
                default_observation = self._get_vector_obs(info)

        # check if environment is done
        done = isinstance(info, TerminalSteps)

        return (default_observation, info.reward, done, {"step": info})

    def _preprocess_single(self, single_visual_obs: np.ndarray) -> np.ndarray:
        """Preprocess single visual observation.

        Args:
            single_visual_obs (np.ndarray): Single visual observation in the form of `np.ndarray`.
        Returns:
            single_visual_obs (np.ndarray): Processed single visual observation in the form of `np.ndarray`.
        """
        if self.uint8_visual:
            return (255.0 * single_visual_obs).astype(np.uint8)
        else:
            return single_visual_obs

    def _get_n_vis_obs(self) -> int:
        """Get the number of visual observations.

        Returns:
            visual observation count (int): Visual observation count value as `int`.
        """
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 3:
                result += 1
        return result

    def _get_vis_obs_shape(self) -> List[Tuple]:
        """Get the shape of the visual observation.

        Returns:
            visual observation shape (list(tuple)): Visual observation shape as a `List(Tuple)`.
        """
        result: List[Tuple] = []
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 3:
                result.append(obs_spec.shape)
        return result

    def _get_vis_obs_list(
        self, step_result: Union[DecisionSteps, TerminalSteps]
    ) -> List[np.ndarray]:
        """Get visual observation list.

        Args:
            step_result (DecisionSteps/TerminalSteps): Decision or terminal step tuple (observation, reward, done, info).
        Returns:
            list of visual observations (list(np.ndarray)): List of visual observation in the form of `List(np.ndarray)`.
        """
        result: List[np.ndarray] = []
        for obs in step_result.obs:
            if len(obs.shape) == 4:
                result.append(obs)
        return result

    def _get_vector_obs(
        self, step_result: Union[DecisionSteps, TerminalSteps]
    ) -> np.ndarray:
        """Get vector observation.

        Args:
            step_result (DecisionSteps/TerminalSteps): Decision or terminal step tuple (observation, reward, done, info).
        Returns:
            vector observations (np.ndarray): Vector observation in the form of `np.ndarray`.
        """
        result: List[np.ndarray] = []
        for obs in step_result.obs:
            if len(obs.shape) == 2:
                result.append(obs)
        return np.concatenate(result, axis=1)

    def _get_vec_obs_size(self) -> int:
        """Get vector observation size.

        Returns:
            vector observations size (int): Vector observation size in the form of `int`.
        """
        result = 0
        for obs_spec in self.group_spec.observation_specs:
            if len(obs_spec.shape) == 1:
                result += obs_spec.shape[0]
        return result

    def render(self, mode="rgb_array") -> List[np.ndarray]:
        """Latest visual observation.

        Note that it will not render a new frame of the environment.

        Args:
            mode (str): Rendering mode as a `str`.
        Returns:
            visual observation (list(np.ndarray)): The latest visual observations.
        """
        return self.visual_obs

    def close(self) -> None:
        """Override _close in your subclass to perform any necessary cleanup. Environments will automatically close() themselves when garbage collected or when the program exits."""
        # Close the Unity environment
        self._env.close()

    def seed(self, seed: Any = None) -> None:
        # TODO: Implement seed.
        """Sets the seed for this env's random number generator(s). Currently not implemented.

        Args:
            seed (int): seed for the environments random.
        """
        logger.warning("Could not seed environment %s", self.name)
        return

    @property
    def metadata(self):
        """Returns render mode.

        Returns:
            render mode (dict): Render mode `rgb_array`.
        """
        return {"render.modes": ["rgb_array"]}

    @property
    def reward_range(self) -> Tuple[float, float]:
        """Returns reward range.

        Returns:
            reward range (Tuple(float, float)): Reward range `Tuple(float, float)`.
        """
        return -float("inf"), float("inf")

    @property
    def action_space(self) -> Space:
        """Returns action space.

        Returns:
            reward space (gym.Space): Action space `gym.Space`.
        """
        return self._action_space

    @property
    def observation_space(self):
        """Returns observation space.

        Returns:
            observation space (gym.Space): Observation space `list(tuple)` or `list(Space)`.
        """
        return self._observation_space


def check_unity_gym_environment(env: HivexGymWrapper) -> None:
    """Check UnityEnvironment to gym wrapper is working.

    Args:
        env (HivexGymWrapper): Hivex UnityEnvironment to gym wrapper `HivexGymWrapper`.
    """
    # Get observation from reset
    obs = env.reset()
    # Check observation shape
    assert isinstance(obs, np.ndarray)
    print(f"Name of the behavior : {env.name}")

    # Generate a random action sample
    actions = np.array([env.action_space[i].sample() for i in range(env.n_agents)])
    # Use generated action and step environment
    obs, rew, done, info = env.step(actions)

    # Check observation shape
    assert isinstance(obs, np.ndarray)
    print("Number of observations : ", len(obs))

    # Check reward shape
    assert isinstance(rew, np.ndarray)
    # Check done shape
    assert isinstance(done, (bool, np.bool_))
    # Check info shape
    assert isinstance(info, dict)

    # TODO: visual observations?
    print(f"There are {len(actions)} actions")

    print(
        f"Check complete. Environment sample specs: actions: {actions};  observations: {obs}; rewards: {rew}, done: {done}"
    )
