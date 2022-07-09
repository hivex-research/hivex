from torch import rand
from .HivexPettingZooWrapper import HivexPettingZooEnv
from mlagents_envs.environment import UnityEnvironment
import numpy as np
import random

from stable_baselines3 import PPO


def run():
    unity_env = UnityEnvironment(
        "./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
        no_graphics=True,
    )

    pz_env = HivexPettingZooEnv(unity_env=unity_env, max_cycles=100)

    model = PPO("MlpPolicy", pz_env, verbose=1)
    model.learn(total_timesteps=25000)


"""
    print_per_step_results = False
    for episode in range(3):
        pz_env.reset()
        # action = spec.action_spec.random_action(len(decision_steps))
        actions = {}
        for agent in enumerate(pz_env.possible_agents):
            actions[agent[1]] = random.randrange(3)
        # pz_env.step(actions)

        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step_count = 0
        while not done:
            # Generate an action for all agents
            for agent in enumerate(pz_env.possible_agents):
                actions[agent[1]] = random.randrange(3)

            # Get the new simulation results
            # (observations, rewards, dones, infos)
            obs, rew, dones, info = pz_env.step(actions)
            done = any(dones.values())

            episode_rewards += sum(rew.values())
            # print(step_count)
            step_count += 1

            # Per step print
            if print_per_step_results:
                print(
                    f"step: {step_count}; agent id: 0; action: {actions}; observations: {obs}; reward: {rew}, done: {done}"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")"""

# pz_env.close()
# print("Closed environment")
