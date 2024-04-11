import os
import yaml
from dotenv import load_dotenv
import os
from pathlib import Path
import wandb
import copy

# RLlib
import ray
from ray import air, tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.utils.test_utils import check_learning_achieved
from ray import train
from ray.air.integrations.wandb import WandbLoggerCallback

# ML-Agents
from mlagents_envs.side_channel.environment_parameters_channel import (
    EnvironmentParametersChannel,
)
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

# Hivex
from environments.aerial_wild_fire_suppression_env import AerialWildFireSuppressionEnv
from sidechannels.metrics_sidechannel import CustomMetricsCallback
from environments.hivex_base_env import GameNames

# LLM Interpretators
from sidechannels.human_command_sidechannel import HumanCommandChannel

# Load the .env file
load_dotenv()

# Retrieve the WANDB API key
wandb_api_key = os.getenv("WANDB_API_KEY")

# FILE_NAME = "D:/dev/hivex_project/hi_marl/env/3DBall/UnityEnvironment.exe"
FILE_NAME = "./env/Multi-Agent-Aerial-Wildfire-Suppression/Multi-Agent-Wild-Fire-Suppression.exe"
# FILE_NAME = None
# The max. number of `step()`s for any episode (per agent) before it'll be reset again automatically.
EPISODE_HORIZON = 3000


# Name of the "Brain", in the WindFarm and all hivex envs this is "Agent"
GAME_NAMES = GameNames
# TODO: why does "torch" not work out of the box?
FRAMEWORK = "torch"
NUM_ROLLOUT_WORKERS = 1
# Number of iterations to train.
STOP_ITERS = 9999
# Number of timesteps to train.
# 2000000
# 1: 2000000
STOP_TIMESTEPS = 400000
# Reward at which we stop training.
STOP_REWARD = 9999.0

DATA_PATH = Path("src/data")

AS_TEST = False

LOCAL_MODE = False


def train(experiment_config, game_name):
    if not LOCAL_MODE:
        wandb.login()

    channel = EnvironmentParametersChannel()
    for key, env_parameter in experiment_config["env_parameters"].items():
        channel.set_float_parameter(key, env_parameter)
    human_intervention_channel = HumanCommandChannel()

    stats_channel = StatsSideChannel()

    policies, policy_mapping_fn = (
        AerialWildFireSuppressionEnv.get_policy_configs_for_game(game_name=game_name)
    )

    # config = config.resources(num_gpus=0)
    # config = config.rollouts(num_rollout_workers=1)

    param_space = (
        PPOConfig()
        .environment(
            "unity3d",
            env_config={
                "file_name": FILE_NAME,
                "episode_horizon": EPISODE_HORIZON,
            },
        )
        .framework(FRAMEWORK)
        .rollouts(
            num_rollout_workers=NUM_ROLLOUT_WORKERS,
            rollout_fragment_length=128,  # in ml agents: time_horizon
        )
        .training(
            lr=0.0003,
            lambda_=0.95,
            gamma=0.995,
            sgd_minibatch_size=256,  # in ml agents: batch_size
            train_batch_size=2048,  # 4096  # in ml agents: buffer_size
            num_sgd_iter=3,
            clip_param=0.2,
            # model={
            #     "conv_filters": [[16, [8, 8], 4], [32, [4, 4], 2]],
            #     "conv_activation": "relu",
            # },
            model={
                # "conv_filters": [[16, [8, 8], 4], [32, [4, 4], 2]],
                "fcnet_hiddens": [256, 256],
            },
        )
        .multi_agent(policies=policies, policy_mapping_fn=policy_mapping_fn)
        # Use GPUs iff `RLLIB_NUM_GPUS` env var set to > 0.
        .resources(
            num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", "0" if LOCAL_MODE else "1")),
            num_gpus_per_worker=0 if LOCAL_MODE else 1,
        )
        .callbacks(CustomMetricsCallback)
    ).to_dict()

    stop = {
        # "training_iteration": STOP_ITERS,
        "timesteps_total": STOP_TIMESTEPS,
        # "episode_reward_mean": STOP_REWARD,
    }

    run_config = {
        "name": experiment_config["name"],
        "checkpoint_config": air.CheckpointConfig(
            checkpoint_frequency=50,
            checkpoint_at_end=True,
        ),
        "verbose": 2,
        "stop": stop,
    }

    run_config.update(experiment_config)

    if not LOCAL_MODE:
        wandb_run = wandb.init(
            project="hivex_human_intervention",
            mode="online",
            config=run_config,
            group=run_config["name"],
            name=f"event_interpreter_data_{experiment_config['name']}",
        )

        wandb_callback = WandbLoggerCallback(
            api_key=wandb_api_key,
            upload_checkpoints=True,
            save_checkpoints=True,
            project="hivex_human_intervention",
        )

    air_run_config = air.RunConfig(
        name=run_config["name"],
        checkpoint_config=run_config["checkpoint_config"],
        verbose=run_config["verbose"],
        stop=run_config["stop"],
        callbacks=[wandb_callback] if not LOCAL_MODE else [],
    )

    tune.register_env(
        "unity3d",
        lambda c: AerialWildFireSuppressionEnv(
            run_config=experiment_config,
            file_name=FILE_NAME,
            episode_horizon=EPISODE_HORIZON,
            stop_time_steps=STOP_TIMESTEPS,
            side_channel=[channel, stats_channel, human_intervention_channel],
        ),
    )

    # Run the experiment
    tuner = tune.Tuner(
        "PPO",
        tune_config=tune.TuneConfig(num_samples=1 if LOCAL_MODE else 10),
        run_config=air_run_config,
        param_space=param_space,
    )
    results = tuner.fit()

    interpretation_data_file = (
        DATA_PATH / f"event_interpreter_data_{experiment_config['name']}.json"
    )

    if run_config["NN_only"] == False and not LOCAL_MODE:
        artifact = wandb.Artifact(
            name="interpretation_data", type="config", description=""
        )
        artifact.add_file(interpretation_data_file)
        wandb_run.log_artifact(artifact_or_path=artifact)

    # And check the results
    if AS_TEST:
        check_learning_achieved(results, STOP_REWARD)

    if not LOCAL_MODE:
        wandb_run.finish()


nn_only = "src/configs/training_config_nn_only.yml"
auto_LLM_grid = "src/configs/training_config_auto_LLM_only_aa_grid.yml"
auto_LLM_and_HI = "src/configs/training_config_auto_LLM_and_HI.yml"

if __name__ == "__main__":
    game_name = GAME_NAMES.WildfireSuppression
    experiment_config_file = nn_only

    ray.init(local_mode=LOCAL_MODE)  # , _temp_dir="C:/ray"
    with open(experiment_config_file, "r") as file:
        experiment_config = yaml.safe_load(file)

    if experiment_config["NN_only"] == True:
        # Your code here to use the combination of model, stop_sequence, and shot
        print(
            f"Model: {experiment_config['model']}, Stop Sequence: {experiment_config['stop_sequence']}, Shot: {experiment_config['shot']}"
        )
        experiment_config_copy = copy.deepcopy(experiment_config)
        experiment_config_copy["name"] = f"{experiment_config['name']}"
        experiment_config_copy["model"] = experiment_config["model"]
        experiment_config_copy["stop_sequence"] = experiment_config["stop_sequence"]
        experiment_config_copy["shot"] = experiment_config["shot"]
        train(experiment_config=experiment_config_copy, game_name=game_name)
    else:
        # Grid search loop
        for model in experiment_config["model"]:
            for stop_sequence in experiment_config["stop_sequence"]:
                for shot in experiment_config["shot"]:
                    # Your code here to use the combination of model, stop_sequence, and shot
                    print(
                        f"Model: {model}, Stop Sequence: {stop_sequence}, Shot: {shot}"
                    )
                    experiment_config_copy = copy.deepcopy(experiment_config)
                    experiment_config_copy["name"] = (
                        f"{experiment_config['name']}_{model}_{stop_sequence[0]}_{shot}"
                    )
                    experiment_config_copy["model"] = model
                    experiment_config_copy["stop_sequence"] = stop_sequence
                    experiment_config_copy["shot"] = shot
                    train(
                        experiment_config=experiment_config_copy,
                        game_name=game_name,
                    )

    ray.shutdown()
