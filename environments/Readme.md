# Training with ML-Agents

Unity's ML-Agents provides us with a set of algorithms we can use to train via CLI. The only thing we need is a config file in `.yaml` format.
In depth guide on training a custom unity environment using ML Agents can be found [here](https://github.com/Unity-Technologies/ml-agents/blob/release_19_docs/docs/Training-ML-Agents.md).

## Config File


## Training

Training command:
```shell
mlagents-learn <trainer-config-file> --env=<env_name> --run-id=<run-identifier>
```

More information can be found using `--help`
```shell
mlagents-learn --help
```

Further useful flags for training:
```shell
--force # override if results with run-id exists
--no-graphics # don't use the unity environment graphics layer - this sometimes decreases training time
--resume # continue training after i.e. a crash
```

## Inference

Inference command:
```shell
mlagents-learn <trainer-config-file> --env=<env_name> --initialize-from=<run-identifier> --run-id=<run-identifier> --resume --inference
```

For inference we still have to provide a config file. Unfortunately inference does not take the `max_steps` into account, so either we have to kill the run manually or set the `learning_rate` to `0`.