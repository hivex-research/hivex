import pytest

# from pytest import raises
from sys import platform

from hivex.training.framework_wrappers.unity_dm_env.unity_dm_env_wrapper import (
    dm_env,
    HivexDmEnvWrapper,
)

from hivex.training.framework_wrappers.unity_gym.unity_gym_wrapper import (
    HivexGymWrapper,
)

from hivex.training.framework_wrappers.unity_stable_baselines3.unity_vec_env_wrapper import (
    HivexVecEnvWrapper,
)

from hivex.training.framework_wrappers.unity_pettingzoo.unity_parallel_env_wrapper import (
    HivexParallelEnvWrapper,
)

from hivex.training.framework_wrappers.wrapper_utils import (
    EnvironmentParametersChannel,
    EngineConfigurationChannel,
    UnityEnvironment,
)

ENV_PATH = ""

if platform == "linux" or platform == "linux2":
    # Linux
    ENV_PATH = "./tests/environments/hivex_test_env_rolling_ball_headless_linux/ML-Rolling-Ball_Unity.x86_64"
elif platform == "win32":
    # Windows
    ENV_PATH = "./tests/environments/hivex_test_env_rolling_ball_headless_win/ML-Rolling-Ball_Unity.exe"

# 0 - RollerAgent w/ continous and discrete actions, vector observations, multi-agent
# 1 - RollerAgent w/ continous actions, vector observations, multi-agent
# 2 - RollerAgent w/ continous actions, vector observations w/ 100 max steps, multi-agent
# 3 - RollerAgent w/ continous actions, vector and visual observations, multi-agent
# 4 - RollerAgent w/ continous actions, visual observations, multi-agent
# 5 - RollerAgent w/ discrete actions, vector observations, multi-agent
# 6 - RollerAgent w/ continous actions, vector observations, single-agent

# The test player was built with ML-Agents Unity package 2.2.1, which sends visual
# observations height x width x channels; mlagents_envs 1.1 (ML-Agents 4) expects
# channels first and refuses to decode them. Types 3 and 4 stay skipped until the
# rolling-ball player is rebuilt with the current package.
VISUAL_SKIP = pytest.mark.skip(
    reason="the rolling-ball test player predates channel-first visual observations"
)
AGENT_TYPE_PARAMETERS = [
    0,
    1,
    2,
    pytest.param(3, marks=VISUAL_SKIP),
    pytest.param(4, marks=VISUAL_SKIP),
    5,
    6,
]

WORKER_ID = 0


def initialize_unity_environment(agentType: int) -> UnityEnvironment:
    global WORKER_ID
    WORKER_ID += 1
    envParameterChannel = EnvironmentParametersChannel()
    envParameterChannel.set_float_parameter("agent_type", agentType)
    engineConfigChannel = EngineConfigurationChannel()
    engineConfigChannel.set_configuration_parameters(time_scale=20.0)

    unity_env = UnityEnvironment(
        file_name=ENV_PATH,
        worker_id=WORKER_ID,
        no_graphics=True,
        side_channels=[envParameterChannel, engineConfigChannel],
    )

    try:
        unity_env.reset()
    except Exception:
        unity_env.close()
        raise

    return unity_env


@pytest.fixture
def unity_env(request):
    """A started test player for the agent type in request.param; closed on teardown,
    also when the test fails, so no Unity process or gRPC thread outlives the test."""
    env = initialize_unity_environment(request.param)
    yield env
    try:
        env.close()
    except Exception:
        pass  # the wrapper closed it already


@pytest.mark.parametrize("unity_env", AGENT_TYPE_PARAMETERS, indirect=True)
def test_dm_env(unity_env):
    dm_env_env = HivexDmEnvWrapper(unity_env=unity_env)
    StepType = dm_env._environment.StepType

    print_per_step_results = False
    for episode in range(2):
        dm_env_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            actions = dm_env_env._action_space.generate_value()

            # Get the new simulation results
            time_step = dm_env_env.step(actions=actions)

            observations = time_step.observation
            rewards = time_step.reward
            done = time_step.step_type == StepType.LAST

            episode_rewards += rewards

            step += 1
            if step == 2000:
                done = True

            # Per step print
            if print_per_step_results:
                print(
                    f"step: {step}; "
                    + f"agent id: {tracked_agent}; "
                    + f"action: {actions[tracked_agent]}; "
                    + f"observations: {observations[tracked_agent]}; "
                    + f"reward: {rewards[tracked_agent]}; "
                    + f"done: {done};"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")

    dm_env_env.env.close()
    print("Closed environment")


@pytest.mark.parametrize("unity_env", AGENT_TYPE_PARAMETERS, indirect=True)
def test_gym(unity_env):
    gym_env = HivexGymWrapper(unity_env=unity_env)

    print_per_step_results = False
    for episode in range(2):
        gym_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            actions = gym_env.generate_rnd_actions()

            # Get the new simulation results
            observations, rewards, terminated, truncated, info = gym_env.step(actions)
            done = any(terminated) or any(truncated)

            episode_rewards += rewards

            step += 1
            if step == 2000:
                done = True

            # Per step print
            if print_per_step_results:
                print(
                    f"step: {step}; "
                    + f"agent id: {tracked_agent}; "
                    + f"action: {actions[tracked_agent]}; "
                    + f"observations: {observations[tracked_agent]}; "
                    + f"reward: {rewards[tracked_agent]}; "
                    + f"done: {done};"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")

    gym_env.close(timeout=0)
    print("Closed environment")


@pytest.mark.parametrize("unity_env", AGENT_TYPE_PARAMETERS, indirect=True)
def test_pettingzoo(unity_env):

    parallel_env = HivexParallelEnvWrapper(unity_env=unity_env)

    print_per_step_results = False
    for episode in range(2):
        tracked_agent = parallel_env.agents[0]
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        parallel_env.reset()
        while not done:
            actions = {
                agent: parallel_env.action_space(agent).sample()
                for agent in parallel_env.agents
            }
            observations, rewards, terminations, truncations, info = parallel_env.step(
                actions
            )
            done = any(terminations)

            episode_rewards += rewards[tracked_agent]

            step += 1
            if step == 2000:
                done = True

            # Per step print
            if print_per_step_results:
                print(
                    f"step: {step}; "
                    + f"agent id: {tracked_agent}; "
                    + f"action: {actions[tracked_agent]}; "
                    + f"observations: {observations[tracked_agent]}; "
                    + f"reward: {rewards[tracked_agent]}; "
                    + f"done: {done};"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")

    parallel_env.close()
    print("Closed environment")


@pytest.mark.parametrize("unity_env", AGENT_TYPE_PARAMETERS, indirect=True)
def test_stable_baselines3(unity_env):
    vec_env = HivexVecEnvWrapper(unity_env=unity_env)

    print_per_step_results = False
    for episode in range(2):
        vec_env.reset()
        tracked_agent = 0
        done = False  # For the tracked_agent
        episode_rewards = 0  # For the tracked_agent
        step = 0
        while not done:
            # Generate an action for all agents
            actions = vec_env.generate_rnd_actions()

            # Get the new simulation results
            observations, rewards, dones, info = vec_env.step(actions)
            done = any(dones)

            episode_rewards += rewards

            step += 1
            if step == 2000:
                done = True

            # Per step print
            if print_per_step_results:
                print(
                    f"step: {step}; "
                    + f"agent id: {tracked_agent}; "
                    + f"action: {actions[tracked_agent]}; "
                    + f"observations: {observations[tracked_agent]}; "
                    + f"reward: {rewards[tracked_agent]}; "
                    + f"done: {done};"
                )
        print(f"Total rewards for episode {episode} is {episode_rewards}")

    vec_env.close()
    print("Closed environment")
