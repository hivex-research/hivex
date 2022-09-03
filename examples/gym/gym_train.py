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
"""HiveX gym training example."""

from hivex.gym.Hivex_gym_wrapper import *
from hivex.utils.Hivex_wrapper_utils import *


def train():
    unity_env = UnityEnvironment(
        file_name="./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
        no_graphics=True,
        seed=0,
    )

    gym_env = HivexGymWrapper(unity_env)

    check_unity_gym_environment(env=gym_env)

    print_per_step_results = False
    for episode in range(3):
        gym_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            actions = np.array(
                [gym_env.action_space[i].sample() for i in range(gym_env.n_agents)]
            )

            # Get the new simulation results
            obs, rew, done, info = gym_env.step(actions)

            episode_rewards += rew

            # Per step print
            if print_per_step_results:
                step += 1
                print(
                    f"step: {step}; agent id: {tracked_agent}; action: {actions[tracked_agent]}; observations: {obs[tracked_agent]}; reward: {rew[tracked_agent]}, done: {done}"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")

    gym_env.close()
    print("Closed environment")


if __name__ == "__main__":
    train()
