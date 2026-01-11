"""
Logging utilities for the Antibiotic Discovery Pipeline.
"""

import logging
import logging.config
import sys
from pathlib import Path
from typing import Optional

import yaml


def setup_logging(
    config_path: Optional[str] = None,
    default_level: int = logging.INFO
) -> None:
    """
    Setup logging configuration.
    
    Args:
        config_path: Path to logging configuration YAML file
        default_level: Default logging level if config not found
    """
    if config_path is None:
        config_path = Path(__file__).parents[2] / "config" / "logging.yaml"
    else:
        config_path = Path(config_path)
    
    # Ensure logs directory exists
    logs_dir = Path(__file__).parents[2] / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    if config_path.exists():
        with open(config_path, "r") as f:
            try:
                config = yaml.safe_load(f)
                
                # Update log file paths to be absolute
                for handler_name, handler_config in config.get("handlers", {}).items():
                    if "filename" in handler_config:
                        handler_config["filename"] = str(
                            Path(__file__).parents[2] / handler_config["filename"]
                        )
                        # Ensure parent directory exists
                        Path(handler_config["filename"]).parent.mkdir(
                            parents=True, exist_ok=True
                        )
                
                logging.config.dictConfig(config)
            except Exception as e:
                print(f"Error loading logging config: {e}", file=sys.stderr)
                logging.basicConfig(level=default_level)
    else:
        logging.basicConfig(
            level=default_level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Configured logger instance
    """
    return logging.getLogger(f"antibiotic_discovery.{name}")


class LoggerMixin:
    """Mixin class to add logging capability to any class."""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for the current class."""
        if not hasattr(self, "_logger"):
            self._logger = get_logger(self.__class__.__name__)
        return self._logger


# Initialize logging on module import
setup_logging()
