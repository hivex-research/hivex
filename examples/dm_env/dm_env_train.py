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
"""HiveX dm_env training example."""

import random

from hivex.dm_env.Hivex_dm_env_wrapper import *

from hivex.utils.Hivex_wrapper_utils import *

# FILE_NAME = "./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe"
ENV_PATH = "./environments/test/hivex_test_env_rolling_ball_headless_win/ML-Rolling-Ball_Unity.exe"


def train():
    channel = EnvironmentParametersChannel()
    agentType = 0
    channel.set_float_parameter("agent_type", agentType)
    unity_env = UnityEnvironment(
        file_name=ENV_PATH, worker_id=0, no_graphics=True, side_channels=[channel]
    )
    unity_env.reset()

    dm_env_env = HivexDmEnvWrapper(unity_env=unity_env)
    StepType = dm_env._environment.StepType

    action_spec = dm_env_env.action_spec()

    print_per_step_results = False
    for episode in range(3):
        dm_env_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            actions = np.array(
                [
                    random.randint(action_spec.minimum, action_spec.maximum - 1)
                    for _ in range(dm_env_env.n_agents)
                ]
            )
            actions = np.array(
                [
                    [
                        (
                            action_space[0].generate_value()
                            if action_space[0] is not None
                            else None
                        ),
                        (
                            [
                                action.generate_value() for action in action_space[1]
                            ]  # if action is not None else None]
                        ),
                    ]
                    for action_space in dm_env_env.action_space()
                ]
            )

            # Get the new simulation results
            time_step = dm_env_env.step(actions=actions)

            obs = time_step.observation
            rew = time_step.reward
            done = time_step.step_type == StepType.LAST

            episode_rewards += rew

            # Per step print
            if print_per_step_results:
                step += 1
                print(
                    f"step: {step}; agent id: {tracked_agent}; action: {actions[tracked_agent]}; observations: {obs[tracked_agent]}; reward: {rew[tracked_agent]}, done: {done}"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")

    dm_env_env.env.close()
    print("Closed environment")


if __name__ == "__main__":
    train()
