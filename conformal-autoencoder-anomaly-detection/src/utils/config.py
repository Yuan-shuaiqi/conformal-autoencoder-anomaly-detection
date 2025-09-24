import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional


class ConfigManager:
    """Manage configuration files and settings."""

    def __init__(self, config_path: Optional[str] = None):

        self.config = {}
        if config_path:
            self.load_config(config_path)

    def load_config(self, config_path: str) -> Dict[str, Any]:

        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(path, 'r') as f:
            if path.suffix in ['.yaml', '.yml']:
                self.config = yaml.safe_load(f)
            elif path.suffix == '.json':
                self.config = json.load(f)
            else:
                raise ValueError(f"Unsupported configuration file format: {path.suffix}")

        return self.config

    def save_config(self, config_path: str) -> None:

        path = Path(config_path)

        with open(path, 'w') as f:
            if path.suffix in ['.yaml', '.yml']:
                yaml.dump(self.config, f, default_flow_style=False)
            elif path.suffix == '.json':
                json.dump(self.config, f, indent=2)
            else:
                raise ValueError(f"Unsupported configuration file format: {path.suffix}")

    def get(self, key: str, default: Any = None) -> Any:

        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:

        keys = key.split('.')
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def get_model_config(self) -> Dict[str, Any]:
        """Get model-specific configuration."""
        return self.get('model', {})

    def get_training_config(self) -> Dict[str, Any]:
        """Get training-specific configuration."""
        return self.get('training', {})

    def get_data_config(self) -> Dict[str, Any]:
        """Get data-specific configuration."""
        return self.get('data', {})