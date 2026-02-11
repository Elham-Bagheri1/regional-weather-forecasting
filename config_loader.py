#config_loader.py

import yaml
import argparse
from pathlib import Path
from typing import Dict, Any, List, Union
from config import HOME_DIR, SAVE_DATA_DIR, NORM_STATS_PATH, BOUNDING_BOX, SMALL_BOX

def load_config_from_yaml(yaml_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load and flatten nested YAML configuration. Includes fallbacks.
    
    Args:
        yaml_path: Path to YAML file
        
    Returns:
        Flattened config dictionary with fallbacks
    """
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)

    config = {}

    # === Flatten top-level sections ===
    for section in ["dataset", "model", "data", "training", "logging"]:
        if section in raw:
            config.update(raw[section])

    # === Add top-level bounding boxes ===
    config["bounding_box_norm"] = raw.get("bounding_box_norm", BOUNDING_BOX)
    config["bounding_box_crop"] = raw.get("bounding_box_crop", None)

    # === Add fallback paths ===
    config["mean_path"] = raw.get("dataset", {}).get("mean_path", NORM_STATS_PATH / "mean.nc")
    config["std_path"]  = raw.get("dataset", {}).get("std_path", NORM_STATS_PATH / "std.nc")
    config["save_dir"]  = raw.get("logging", {}).get("save_dir", SAVE_DATA_DIR)
    config["log_dir"]   = raw.get("logging", {}).get("log_dir", HOME_DIR / "logs")

    # === Ensure cache dir exists ===
    cache_dir = config["save_dir"] / "pos_emb_cache" if isinstance(config["save_dir"], Path) else Path(config["save_dir"]) / "pos_emb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    config["pos_emb_cache_dir"] = str(cache_dir)

    return config

def parse_cli_overrides(cli_args: List[str], base_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Override YAML config with CLI arguments.
    """
    parser = argparse.ArgumentParser()

    valid_keys = set(base_config.keys())

    for key, value in base_config.items():
        if isinstance(value, bool):
            parser.add_argument(f"--{key}", type=lambda x: x.lower() in ["true", "1", "yes"])
        elif isinstance(value, int):
            parser.add_argument(f"--{key}", type=int)
        elif isinstance(value, float):
            parser.add_argument(f"--{key}", type=float)
        elif isinstance(value, list):
            parser.add_argument(f"--{key}", type=lambda s: s.strip("[]").replace('"', '').replace("'", "").split(","))
        else:
            parser.add_argument(f"--{key}", type=str)

    args, unknown = parser.parse_known_args(cli_args)
    overrides = {k: v for k, v in vars(args).items() if v is not None}

    unknown_keys = set(overrides.keys()) - valid_keys
    if unknown_keys:
        raise KeyError(f"[❌ Unknown CLI override keys]: {unknown_keys}")

    base_config.update(overrides)
    return base_config

