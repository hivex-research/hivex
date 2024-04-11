import wandb
import os
from dotenv import load_dotenv
import tensorflow as tf
import yaml

load_dotenv()


def get_all_file_paths(root_dir):
    file_paths = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            file_path = os.path.join(dirpath, filename)
            file_paths.append(file_path)
    return file_paths


def tfevents_to_wandb(tfevents_file, config):
    # Read the TensorFlow event file
    raw_dataset = tf.data.TFRecordDataset(tfevents_file)
    for raw_record in raw_dataset:
        event = tf.compat.v1.Event.FromString(raw_record.numpy())
        for value in event.summary.value:
            # Assuming the summary is a scalar (e.g., loss, accuracy)
            if value.HasField("simple_value"):
                env_param = value.tag.split("/")[-1]

                if env_param in config["environment_parameters"]:
                    env_param_value = config["environment_parameters"][env_param][
                        "curriculum"
                    ][0]["value"]["sampler_parameters"]["value"]
                    wandb.log({value.tag: env_param_value})
                else:
                    wandb.log({value.tag: value.simple_value})


def convert_and_upload(results_path, test_train_list=["train", "test"]):
    from pathlib import Path

    path = Path(results_path)

    test_train_group_names = []
    test_train_entries = []

    wandb.login()

    for entry in path.iterdir():
        if entry.is_dir():
            print(f"{entry} is a directory")
            if entry.name in test_train_list:
                test_train_group_names.append(f"{path.stem}_{entry.name}")
                test_train_entries.append(entry)
            elif entry.name != "train" and entry.name != "test":
                print(f"unexpected folder in results: {entry.name}")
                return

    for i in range(len(test_train_group_names)):
        path = Path(test_train_entries[i])

        for run in path.iterdir():
            wandb.init(
                project="hivex",
                mode="online",
                group=test_train_group_names[i],
                name=run.stem,
                entity="p-d-siedler",
            )

            files_to_upload = get_all_file_paths(run)

            for file_path in files_to_upload:
                wandb.save(file_path, base_path=run)

                if "events.out.tfevents." in file_path:
                    with open(run / "configuration.yaml", "r") as file:
                        data = yaml.safe_load(file)

                    tfevents_to_wandb(file_path, config=data)

            wandb.finish()
            print("")


wind_farm = "C:/Users/pdsie/Documents/hivex_train/results/WindFarm"
wild_fire = "C:/Users/pdsie/Documents/hivex_train/results/Wildfire"
reforestation = "C:/Users/pdsie/Documents/hivex_train/results/Reforestation"
ocean_plastic_collector = (
    "C:/Users/pdsie/Documents/hivex_train/results/OceanPlasticCollector"
)
aerial_wild_fire_suppression = (
    "C:/Users/pdsie/Documents/hivex_train/results/AerialWildfireSuppression"
)

if __name__ == "__main__":
    # convert_and_upload(results_path=wind_farm)
    # convert_and_upload(results_path=wild_fire)
    # convert_and_upload(results_path=reforestation)
    # convert_and_upload(results_path=ocean_plastic_collector)
    convert_and_upload(
        results_path=aerial_wild_fire_suppression, test_train_list=["train"]
    )
