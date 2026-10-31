import yaml
import operator
import itertools
from functools import reduce
from pathlib import Path
from tqdm import tqdm
import os

from hivex.environments import resolve_env_path

ROOT = Path(__file__).parent


def construct_command(config_path, experiment_name="", force=True, train=True):
    base_cmd = "mlagents-learn"
    midfix = "train" if train else "test"
    run_id = "--run-id=" + (
        f"{experiment_name}/{midfix}/{config_path.stem}"
        if experiment_name != ""
        else config_path.stem
    )
    force = "--force" if force else ""
    all_cmds = [base_cmd, config_path.as_posix(), run_id, force]

    cmd = " ".join(all_cmds)
    print(f"running cmd: {cmd}")
    return cmd


def nested_dict_pairs_iterator(dict_obj):
    """This function accepts a nested dictionary as argument
    and iterate over all values of nested dictionaries
    """
    # Iterate over all key-value pairs of dict argument
    for key, value in dict_obj.items():
        # Check if value is of dict type
        if isinstance(value, dict):
            # If value is dict then iterate over all its values
            for pair in nested_dict_pairs_iterator(value):
                yield (key, *pair)
        else:
            # If value is not dict type then yield the value
            yield (key, value)


def getFromDict(dataDict, mapList):
    return reduce(operator.getitem, mapList, dataDict)


def setInDict(dataDict, mapList, value):
    getFromDict(dataDict, mapList[:-1])[mapList[-1]] = value


def create_config_files(
    experiment_name: str,
    config_path: Path,
    output_folder_path: Path,
    run_count: int = 1,
):

    tmp_file_paths = []
    with open(ROOT.as_posix() + config_path.as_posix(), "r") as f:
        configuration = yaml.safe_load(f)

        # The player: env_settings.env_path names one directly (a leading slash means
        # relative to this folder), otherwise the published environment/version is fetched.
        env_path = configuration["env_settings"].get("env_path")
        if env_path:
            if env_path.startswith("/"):
                env_path = ROOT.as_posix() + env_path
        else:
            env_path = resolve_env_path(configuration)
        configuration["env_settings"]["env_path"] = env_path
        # `environment: {name, version}` is read by hivex.environments only; mlagents-learn
        # rejects it as an unknown option.
        configuration.pop("environment", None)

        all_range_parameter_keys = []
        all_range_parameter_values = []

        for item in nested_dict_pairs_iterator(configuration):
            # lists under env_settings (env_args) are values, not sweeps
            if item[0] == "env_settings":
                continue
            # if the leafe item is a list
            if type(item[-1]) == list:
                all_range_parameter_keys.append(item[:-1])
                all_range_parameter_values.append(item[-1])

        parameter_permutations = list(itertools.product(*all_range_parameter_values))
        base_seed = configuration.get("env_settings", {}).get("seed")
        explicit_env_seed = configuration.get("environment_parameters", {}).get("seed")
        explicit_port_term = configuration.get("environment_parameters", {}).get("worker_seed_offset")

        for test_run_id in range(run_count):
            for _, parameter_permutation in enumerate(parameter_permutations):
                new_configuration = configuration
                # repeated runs must differ in seed, otherwise they are (near-)identical
                if base_seed is not None:
                    run_seed = base_seed + test_run_id
                    new_configuration["env_settings"]["seed"] = run_seed
                    # One seed controls everything: the trainer seed is also the environment's
                    # `seed` parameter, so the worlds are built from the number in the config.
                    # Parallel workers of one run would otherwise see identical worlds, so the
                    # port term (7907 x worker port) is switched on for them.
                    # A `seed` / `worker_seed_offset` written in the config's
                    # environment_parameters wins.
                    env_params = new_configuration.setdefault("environment_parameters", {})
                    if explicit_env_seed is None:
                        env_params["seed"] = run_seed
                    if explicit_port_term is None:
                        num_envs = new_configuration["env_settings"].get("num_envs", 1)
                        env_params["worker_seed_offset"] = 1 if num_envs > 1 else 0
                name_suffix = ""
                for key, value in zip(all_range_parameter_keys, parameter_permutation):
                    setInDict(new_configuration, key, value)
                    name_suffix += (
                        "_" + str(key[-1]) + "_" + str(value).replace(".", "")
                    )

                tmp_file_name = f"{experiment_name}{name_suffix}_run_id_{test_run_id}_{output_folder_path.stem}.yaml"

                tmp_file_path = output_folder_path / tmp_file_name
                tmp_file_paths.append(tmp_file_path)
                with open(tmp_file_path, "w") as outfile:
                    yaml.dump(new_configuration, outfile, default_flow_style=False)

    return tmp_file_paths


def create_training_config_files(
    experiment_name: str, train_config_path: Path, train_run_count: int
):

    output_folder_path = ROOT / Path("configs/mlagents/tmp/train")
    output_folder_path.mkdir(parents=True, exist_ok=True)

    return create_config_files(
        experiment_name=experiment_name,
        config_path=train_config_path,
        output_folder_path=output_folder_path,
        run_count=train_run_count,
    )


def derive_test_config(config_path: Path, test_max_steps: int = None) -> Path:
    """Derive a test config from the train config by zeroing learning rates,
    setting schedule to constant, changing seed, and optionally overriding max_steps."""
    output_folder_path = ROOT / Path("configs/mlagents/tmp")
    output_folder_path.mkdir(parents=True, exist_ok=True)

    with open(ROOT.as_posix() + config_path.as_posix(), "r") as f:
        config = yaml.safe_load(f)

    # Zero out all learning rates
    for behavior in config.get("behaviors", {}).values():
        hp = behavior.get("hyperparameters", {})
        if "learning_rate" in hp:
            hp["learning_rate"] = 0
        if "learning_rate_schedule" in hp:
            hp["learning_rate_schedule"] = "constant"
        for signal in behavior.get("reward_signals", {}).values():
            if "learning_rate" in signal:
                signal["learning_rate"] = 0
        if test_max_steps is not None:
            behavior["max_steps"] = test_max_steps

    # Change seed for inference
    if "env_settings" in config:
        train_seed = config["env_settings"].get("seed", 5000)
        config["env_settings"]["seed"] = train_seed + 1000

    test_config_path = output_folder_path / f"{config_path.stem}_test.yaml"
    with open(test_config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # Return a relative path that create_config_files can use
    return Path("/" + str(test_config_path.relative_to(ROOT)).replace("\\", "/"))


def create_test_config_files(
    config_path: Path, experiment_name: str, test_run_count: int, test_max_steps: int = None
):

    output_folder_path = ROOT / Path("configs/mlagents/tmp/test")
    output_folder_path.mkdir(parents=True, exist_ok=True)

    train_results_dir = Path(f"results/{experiment_name}/train")

    test_config_path = derive_test_config(config_path, test_max_steps)

    temp_test_config_file_paths = create_config_files(
        experiment_name=experiment_name,
        config_path=test_config_path,
        output_folder_path=output_folder_path,
        run_count=test_run_count,
    )

    for test_config_path in temp_test_config_file_paths:
        test_params_split = (
            test_config_path.stem.replace(f"{experiment_name}_", "")
            .replace("_test", "")
            .split("_")
        )
        test_params = [
            test_params_split[index - 1] + "_" + test_params_split[index]
            for index in range(len(test_params_split))
            if test_params_split[index].isnumeric()
        ]
        # remove id
        # test_params = [test_param for test_param in test_params if "id" not in test_param]

        for train_folder_name in os.listdir(train_results_dir):
            # if "run_id_0" not in train_folder_name:
            #     continue
            train_params_split = (
                train_folder_name.replace(f"{experiment_name}_", "")
                .replace("_train", "")
                .split("_")
            )
            train_params = [
                train_params_split[index - 1] + "_" + train_params_split[index]
                for index in range(len(train_params_split))
                if train_params_split[index].isnumeric()
            ]
            # remove id
            # train_params = [train_param for train_param in train_params if "id" not in train_param]

            match_count = 0
            for train_param in train_params:
                if train_param in test_params:
                    match_count += 1

            if match_count == len(train_params):
                with open(test_config_path, "r") as f:
                    configuration = yaml.safe_load(f)
                    configuration["behaviors"]["Agent"]["init_path"] = str(
                        (
                            train_results_dir
                            / train_folder_name
                            / "Agent/checkpoint.pt"
                        ).absolute()
                    )
                f.close()
                with open(test_config_path, "w") as f:
                    yaml.dump(configuration, f)
                f.close()
                break

    return temp_test_config_file_paths


def delete_folder(folder_path):
    path = Path(folder_path)
    try:
        for file in path.glob("**/*"):
            if file.is_file():
                file.unlink()
        path.rmdir()
        print(f"Successfully deleted folder: {folder_path}")
    except OSError as e:
        print(f"Error deleting folder: {folder_path} - {e}")


def clean_temp_configs():
    # relative to this folder, not the working directory the pipeline was started from
    delete_folder(folder_path=ROOT / "configs/mlagents/tmp/train")
    delete_folder(folder_path=ROOT / "configs/mlagents/tmp/test")
    delete_folder(folder_path=ROOT / "configs/mlagents/tmp")


def load_hivex_config(config_file_path: Path):
    with open(config_file_path, "r") as f:
        config = yaml.safe_load(f)
    return {
        "experiment_name": config["experiment_name"],
        "config_path": Path(config["config_path"]),
        "test_run_count": config.get("test_run_count", 1),
        "train_run_count": config.get("train_run_count", 1),
        "test_max_steps": config.get("test_max_steps", None),
    }
