from util.import_util import script_imports

script_imports()

from modules.ui.TrainUI import TrainUI
import wandb  # Import Weights and Biases library

def main():
    ui = TrainUI()
    
    # Initialize Weights and Biases
    wandb.init(project="your_project_name", entity="your_entity")
    
    # Log hyperparameters
    wandb.config.update({
        "learning_rate": 0.01,
        "batch_size": 32,
        "epochs": 10
    })
    
    ui.mainloop()
    
    # Log final model performance
    wandb.log({"final_accuracy": ui.get_final_accuracy()})

if __name__ == '__main__':
    main()