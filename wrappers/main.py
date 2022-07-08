import Hivex_Unity_test

# import Hivex_UnityGymWrapper_test
# import HivexPettingZooWrapper_test
# import parallel_test

# from HivexPettingZooWrapper import HivexPettingZooEnv
from mlagents_envs.environment import UnityEnvironment

# from mlagents.trainers import learn
# from mlagents.trainers.settings import RunOptions
from mlagents.trainers.cli_utils import parser


import StableBaselines

# import supersuit

import gym

# from stable_baselines.common.policies import MlpPolicy
# from stable_baselines.common import make_vec_env
# from stable_baselines import PPO2
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
import torch as th


def _dummy_schedule(progress_remaining: float) -> float:
    """(float) Useful for pickling policy."""
    del progress_remaining
    return 0.0


if __name__ == "__main__":
    # Hivex_Unity_test.run()
    # Hivex_UnityGymWrapper_test.run()
    # HivexPettingZooWrapper_test.run()
    unity_env = UnityEnvironment(
        "./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
        no_graphics=True,
    )
    """
    pz_env = HivexPettingZooEnv(unity_env=unity_env, max_cycles=100)
    parallel_test.parallel_api_test(pz_env, num_cycles=100)
    print("test done")"""

    """options = learn.parse_command_line(
        argv=[
            "trainer_config_path=config/ppo/Turbine.yaml",
            "--env=./environments/hivex_WindFarm_x86_64/Wind-Farm-Agents_Unity.exe",
            "--run-id=test_000",
        ]
    )
    learn.run_training(run_seed=0, options=options, num_areas=8)"""

    env = StableBaselines.HivexVecEnv(env=unity_env)

    net_arch_list = [
        [32],
        [32, 32],
        [32, 32, 32],
        [64],
        [64, 64],
        [64, 64, 64],
        [128],
        [128, 128],
        [128, 128, 128],
    ]

    gammas = [0.8, 0.85, 0.9, 0.95, 0.99]  # 0.9

    net_default_list = [[20, 20, 20]]

    gae_lambdas = [0.8, 0.85, 0.9, 0.95, 0.96, 0.97, 0.98, 0.99]  # 0.95

    batch_sizes = [8, 16, 32, 64, 128, 256, 512]

    n_epochss = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    for hyperparameter in n_epochss:
        """policy = ActorCriticPolicy(
            net_arch=net_arch,
            observation_space=env.observation_space,
            action_space=env.action_space,
            lr_schedule=_dummy_schedule,
        )"""
        policy_kwargs = dict(
            net_arch=net_default_list[0],
            ortho_init=False,
            log_std_init=-2,
            activation_fn=th.nn.ReLU,
        )
        model = PPO(
            "MlpPolicy",
            env=env,
            verbose=1,
            n_steps=2000,
            tensorboard_log="./experiments/SB3_test_8/"
            + "_".join([str(s) for s in [hyperparameter]]),
            ###
            batch_size=32,  # -> 32
            gamma=0.9,
            n_epochs=hyperparameter,  # 3
            gae_lambda=0.95,  # Typical range: 0.9 - 0.95
            clip_range=0.2,
            # use_sde=True,
            # sde_sample_freq=4,
            learning_rate=3e-5,
            ###
            policy_kwargs=policy_kwargs,
        )

        from stable_baselines3.common.callbacks import EvalCallback

        eval_callback = EvalCallback(
            env,
            best_model_save_path="./logs/",
            log_path="./logs/",
            eval_freq=500,
            deterministic=True,
            render=False,
            verbose=1,
        )

        model.learn(total_timesteps=1e6)  # , callback=eval_callback)

        model.save("ppo_windfarm_test")

    env.close()
