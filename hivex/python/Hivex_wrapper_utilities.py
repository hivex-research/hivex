from mlagents_envs.environment import UnityEnvironment
from typing import Tuple, Dict

from gym import error


class HivexUnityGymException(error.Error):
    """
    Any error related to the gym wrapper of ml-agents.
    """

    pass


def check_unity_environment(
    env: UnityEnvironment,
) -> Tuple(str, Dict()):
    # We will only consider the first Behavior
    behavior_name = list(env.behavior_specs)[0]
    print(f"Name of the behavior: {behavior_name}")
    spec = env.behavior_specs[behavior_name]

    # Examine the number of observations per Agent
    obs = spec.observation_specs
    print("Number of observations: ", len(obs))

    # Is there a visual observation ?
    # Visual observation have 3 dimensions: Height, Width and number of channels
    vis_obs = any(len(spec.shape) == 3 for spec in obs)
    print("Is there a visual observation?", vis_obs)

    # Is the Action continuous or discrete?
    actions = 0
    if spec.action_spec.continuous_size > 0:
        print(f"There are {spec.action_spec.continuous_size} continuous actions")
        actions += spec.action_spec.continuous_size
    if spec.action_spec.is_discrete():
        print(f"There are {spec.action_spec.discrete_size} discrete actions")
        actions += spec.action_spec.discrete_size

    # For discrete actions only : How many different options does each action have?
    if spec.action_spec.discrete_size > 0:
        for action, branch_size in enumerate(spec.action_spec.discrete_branches):
            print(f"Action number {action} has {branch_size} different options")

    decision_steps, terminal_steps = env.get_steps(behavior_name)

    env.set_actions(behavior_name, spec.action_spec.empty_action(len(decision_steps)))

    print(
        f"Check complete. Environment sample specs: actions: {actions};  observations: {obs}; rewards: {decision_steps.reward}, done: {terminal_steps.interrupted}"
    )

    return (behavior_name, spec)
