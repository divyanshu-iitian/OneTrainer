from util.import_util import script_imports

script_imports()

import json
import wandb  # Import WandB library

from modules.util import create
from modules.util.args.TrainArgs import TrainArgs
from modules.util.callbacks.TrainCallbacks import TrainCallbacks
from modules.util.commands.TrainCommands import TrainCommands
from modules.util.config.SecretsConfig import SecretsConfig
from modules.util.config.TrainConfig import TrainConfig


def main():
    args = TrainArgs.parse_args()
    callbacks = TrainCallbacks()
    commands = TrainCommands()

    train_config = TrainConfig.default_values()
    with open(args.config_path, "r") as f:
        train_config.from_dict(json.load(f))

    try:
        with open("secrets.json" if args.secrets_path is None else args.secrets_path, "r") as f:
            secrets_dict=json.load(f)
            train_config.secrets = SecretsConfig.default_values().from_dict(secrets_dict)
    except FileNotFoundError:
        if args.secrets_path is not None:
            raise

    trainer = create.create_trainer(train_config, callbacks, commands)

    wandb.init(project="your_project_name", config=train_config.to_dict())  # Initialize WandB
    trainer.start()

    canceled = False
    try:
        trainer.train()
    except KeyboardInterrupt:
        canceled = True

    if not canceled or train_config.backup_before_save:
        trainer.end()

    wandb.finish()  # Finish the WandB run


if __name__ == '__main__':
    main()
```

**Explanation of Changes:**
1. **Imported `wandb` library**: Added at the beginning to use the Weights and Biases library.
2. **Initialized WandB**: Added `wandb.init(project="your_project_name", config=train_config.to_dict())` to initialize a new run in WandB with the project name and configuration.
3. **Finished WandB Run**: Added `wandb.finish()` at the end of the script to properly close the WandB run.
