import os
import yaml
from dotenv import load_dotenv
import os
from pathlib import Path
import wandb
import pytest

# RLlib
# import ray
# from ray import air, tune
# from ray.rllib.algorithms.ppo import PPOConfig
# from ray.rllib.utils.test_utils import check_learning_achieved
# from ray.rllib.models import ModelCatalog
# from ray import train
# from ray.rllib.models.torch.complex_input_net import ComplexInputNetwork
# from ray.air.integrations.wandb import WandbLoggerCallback

# # ML-Agents
# from mlagents_envs.side_channel.environment_parameters_channel import (
#     EnvironmentParametersChannel,
# )
# from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
# from hivex.wrappers.unity_rllib.rllib_unity_3d_env_wrapper import RLlibUnityEnv
# from hivex.wrappers.unity_rllib.rllib_unity_3d_callbacks import CustomMetricsCallback

# Load the .env file
load_dotenv()

# Retrieve the WANDB API key
wandb_api_key = os.getenv("WANDB_API_KEY")

# TODO:
FILE_NAME = "./environments/AerialWildfireSuppression/xxxx.exe"
# The max. number of `step()`s for any episode (per agent) before it'll be reset again automatically.
EPISODE_HORIZON = 3000
# Name of the "Brain", in the WindFarm and all hivex envs this is "Agent"
# TODO: change to more specific name "AerialWildfireSuppressionAgent"
GAME_NAME = "Agent"
# TODO: why does "torch" not work out of the box?
FRAMEWORK = "torch"
NUM_ROLLOUT_WORKERS = 1
# Number of iterations to train.
STOP_ITERS = 9999
# Number of timesteps to train.
STOP_TIMESTEPS = 2000
# Reward at which we stop training.
STOP_REWARD = 9999.0

DATA_PATH = Path("tests/rllib_train")

AS_TEST = False


# TODO: add all configs for all environments
aerial_wildfire_suppression = "tests/rllib_train/rllib_training_config.yml"


@pytest.mark.parametrize("run_config_path", aerial_wildfire_suppression)
def test_rllib_train(run_config_path):
    # ray.init(local_mode=True)

    # ModelCatalog.register_custom_model("complex", ComplexInputNetwork)

    # with open(run_config_path, "r") as file:
    #     experiment_config = yaml.safe_load(file)

    # channel = EnvironmentParametersChannel()
    # for key, env_parameter in experiment_config["env_parameters"].items():
    #     channel.set_float_parameter(key, env_parameter)

    # stats_channel = StatsSideChannel()

    # tune.register_env(
    #     "unity3d",
    #     lambda c: RLlibUnityEnv(
    #         run_config=experiment_config,
    #         file_name=FILE_NAME,
    #         episode_horizon=EPISODE_HORIZON,
    #         side_channel=[channel, stats_channel],
    #     ),
    # )

    # policies, policy_mapping_fn = RLlibUnityEnv.get_policy_configs_for_game(
    #     game_name=GAME_NAME
    # )

    # param_space = (
    #     PPOConfig()
    #     .environment(
    #         "unity3d",
    #         env_config={
    #             "file_name": FILE_NAME,
    #             "episode_horizon": EPISODE_HORIZON,
    #         },
    #     )
    #     .framework(FRAMEWORK)
    #     .rollouts(
    #         num_rollout_workers=NUM_ROLLOUT_WORKERS,
    #         rollout_fragment_length=128,  # in ml agents: time_horizon
    #     )
    #     .training(
    #         lr=0.0003,
    #         lambda_=0.95,
    #         gamma=0.995,
    #         sgd_minibatch_size=256,  # in ml agents: batch_size
    #         train_batch_size=2048,  # 4096  # in ml agents: buffer_size
    #         num_sgd_iter=3,
    #         clip_param=0.2,
    #         # model={
    #         #     "conv_filters": [[16, [8, 8], 4], [32, [4, 4], 2]],
    #         #     "conv_activation": "relu",
    #         # },
    #         model={
    #             # "conv_filters": [[16, [8, 8], 4], [32, [4, 4], 2]],
    #             "fcnet_hiddens": [256, 256],
    #         },
    #     )
    #     .multi_agent(policies=policies, policy_mapping_fn=policy_mapping_fn)
    #     # Use GPUs iff `RLLIB_NUM_GPUS` env var set to > 0.
    #     .resources(
    #         num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", "1")),
    #         num_gpus_per_worker=1,
    #         # num_learner_workers=1,
    #         # num_gpus_per_learner_worker=1,
    #     )
    #     .callbacks(CustomMetricsCallback)
    # ).to_dict()

    # stop = {
    #     # "training_iteration": STOP_ITERS,
    #     "timesteps_total": STOP_TIMESTEPS,
    #     # "episode_reward_mean": STOP_REWARD,
    # }

    # run_config = {
    #     "name": experiment_config["name"],
    #     "checkpoint_config": air.CheckpointConfig(
    #         checkpoint_frequency=50,
    #         checkpoint_at_end=True,
    #     ),
    #     "verbose": 2,
    #     "stop": stop,
    # }

    # # wandb.init(
    # #     project="hivex",
    # #     mode="online",
    # #     config=run_config,
    # #     wandb_api_key=wandb_api_key,
    # #     upload_checkpoints=True,
    # #     save_checkpoints=True,
    # # )

    # run_config_obj = air.RunConfig(**run_config, callbacks=[WandbLoggerCallback()])

    # # Run the experiment.
    # results = tune.Tuner(
    #     "PPO",
    #     tune_config=tune.TuneConfig(num_samples=1),
    #     run_config=run_config_obj,
    #     param_space=param_space,
    # ).fit()

    # # wandb.save(run_config_path)

    # # And check the results.
    # if AS_TEST:
    #     check_learning_achieved(results, STOP_REWARD)

    # ray.shutdown()
    # wandb.finish()
    pass
