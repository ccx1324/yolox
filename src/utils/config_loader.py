import yaml
from pathlib import Path
import os

_config = None
CONFIG_PATH = Path(__file__).parent.parent.parent / "configs" / "data_config.yaml"

def get_data_config():
    """
    Loads the data configuration from configs/data_config.yaml.
    The result is cached, so the file is only read once.

    Returns:
        dict: A dictionary containing the dataset configurations.
    """
    global _config
    if _config is None:
        if not os.path.exists(CONFIG_PATH):
            raise FileNotFoundError(
                f"Configuration file not found at: {CONFIG_PATH}\n"
                "Please ensure 'configs/data_config.yaml' exists."
            )
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            _config = yaml.safe_load(f)
    return _config

def get_model_config():
    """
    Loads the model configuration from configs/model_config.yaml.

    Returns:
        dict: A dictionary containing the model configurations.
    """
    MODEL_CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'configs', 'model_config.yaml')
    if not os.path.exists(MODEL_CONFIG_PATH):
        raise FileNotFoundError(f"Model config file not found at: {MODEL_CONFIG_PATH}")
    with open(MODEL_CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

if __name__ == '__main__':
    # Example of how to use it
    config = get_data_config()
    print("--- Loaded Configuration ---")
    print(config)
    print("\n--- Accessing COCO config ---")
    print(config.get('DATASETS', {}).get('COCO'))
    print("\n--- Accessing VOC config ---")
    print(config.get('DATASETS', {}).get('VOC'))
