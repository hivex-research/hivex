from Gym.Hivex_UnityGymWrapper import *
from mlagents_envs.environment import UnityEnvironment
from typing import Tuple


# TODO adjust to unity checker
def check_unity_gym_environment(env: HivexUnityToGymWrapper) -> None:
    obs = env.reset()
    assert isinstance(obs, np.ndarray)
    print(f"Name of the behavior : {env.name}")

    actions = np.array([env.action_space[i].sample() for i in range(env.n_agents)])
    obs, rew, done, info = env.step(actions)

    assert isinstance(obs, np.ndarray)
    assert isinstance(rew, np.ndarray)
    assert isinstance(done, (bool, np.bool_))
    assert isinstance(info, dict)

    # Examine the number of observations per Agent
    # print("Number of observations : ", len(spec.observation_specs))

    # print("Is there a visual observation ?", vis_obs)
    # How many actions are possible ?
    # print(f"There are {spec.action_size} action(s)")

    print(
        f"Check complete. Environment sample specs: actions: {actions};  observations: {obs}; rewards: {rew}, done: {done}"
    )


def check_unity_environment(
    env: UnityEnvironment,
):  # -> Tuple(str, Dict()):
    # We will only consider the first Behavior
    behavior_name = list(env.behavior_specs)[0]
    print(f"Name of the behavior : {behavior_name}")
    spec = env.behavior_specs[behavior_name]

    # Examine the number of observations per Agent
    print("Number of observations : ", len(spec.observation_specs))

    # Is there a visual observation ?
    # Visual observation have 3 dimensions: Height, Width and number of channels
    vis_obs = any(len(spec.shape) == 3 for spec in spec.observation_specs)
    print("Is there a visual observation ?", vis_obs)

    # Is the Action continuous or multi-discrete ?
    if spec.action_spec.continuous_size > 0:
        print(f"There are {spec.action_spec.continuous_size} continuous actions")
    if spec.action_spec.is_discrete():
        print(f"There are {spec.action_spec.discrete_size} discrete actions")

    # How many actions are possible ?
    # print(f"There are {spec.action_size} action(s)")

    # For discrete actions only : How many different options does each action has ?
    if spec.action_spec.discrete_size > 0:
        for action, branch_size in enumerate(spec.action_spec.discrete_branches):
            print(f"Action number {action} has {branch_size} different options")

    decision_steps, terminal_steps = env.get_steps(behavior_name)

    env.set_actions(behavior_name, spec.action_spec.empty_action(len(decision_steps)))

    return (behavior_name, spec)
