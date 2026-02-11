# config.py
import torch
from pathlib import Path
from datetime import datetime
import os
from typing import Dict, Any, Optional
import logging
import logging.handlers
import sys
yaml = None
try:
    import yaml
except ImportError:
    pass

logger = logging.getLogger(__name__)

# Define root and data paths for public use
HOME_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path(os.getcwd())

# Project root and data directories
PROJECT_ROOT = HOME_DIR
DATA_DIR = PROJECT_ROOT / "data"

# Normalization stats (mean.nc, std.nc)
NORM_STATS_PATH = Path(os.getenv("WEATHER_NORM_STATS_DIR", DATA_DIR / "norm_stats"))

# Raw and preprocessed URMA data
SAVE_DATA_DIR = Path(os.getenv("WEATHER_RAW_DIR", DATA_DIR / "raw_urma"))

# Scratch and checkpoints
SCRATCH_DIR = Path(os.getenv("WEATHER_SCRATCH_DIR", PROJECT_ROOT / "scratch"))
CHECKPOINT_DIR = Path(os.getenv("WEATHER_CHECKPOINT_DIR", PROJECT_ROOT / "checkpoints"))
INPUT_VARIABLES = ["t2m", "d2m", "u10", "v10", "sp", "tcc", "ceil", "vis",  "wdir10", "sh2", "orog"] #"i10fg", IS INVALID FOR MOST
VALID_RATIO_THRESHOLD = 0.9
TARGET_VARIABLES = ["t2m"]
# Ontario bounding box
BOUNDING_BOX = {
    "min_lat": 41,
    "max_lat": 57,
    "min_lon": -96.0,
    "max_lon": -73.0,
}

# # Smaller bounding box
# SMALL_BOX = {
#     "min_lat": 42,
#     "max_lat": 44,
#     "min_lon": -82,
#     "max_lon": -80,
# }

# Expanded south-western ontario
SMALL_BOX= {
    "min_lat": 42.1,   # southern border (just below Windsor/Sarnia)
    "max_lat": 44.0,   # northern edge (covers Barrie, KW, Guelph, and more)
    "min_lon": -83.2,  # just west of Windsor/Sarnia
    "max_lon": -78.9,  # just east of Niagara/St. Catharines
}

# CROP_DIVISOR=64
CROP_DIVISOR=16

def get_active_bounding_box(use_small_box: bool = False):
    return SMALL_BOX if use_small_box else BOUNDING_BOX



def setup_logging(
    log_dir: Path,
    run_id: str,
    level: int = logging.INFO,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    log_file = log_dir / f"{run_id}.log"
    file_handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=10*1024*1024, backupCount=5)
    file_handler.setLevel(file_level)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)

    error_file = log_dir / f"{run_id}_error.log"
    error_handler = logging.handlers.RotatingFileHandler(error_file, maxBytes=10*1024*1024, backupCount=5)
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(file_formatter)
    root_logger.addHandler(error_handler)

def get_default_config(yaml_path: Optional[Path] = None,run_mode: str = "train") -> Dict[str, Any]:
    run_id = f"{run_mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    pos_emb_cache_dir = SCRATCH_DIR / "pos_emb_cache"
    pos_emb_cache_dir.mkdir(parents=True, exist_ok=True)
    base_log_dir = HOME_DIR / "logs"
    log_dir = base_log_dir / run_mode
    setup_logging(log_dir, run_id)

    config = {
        # Dataset & Normalization
        "mean_path": str(NORM_STATS_PATH / "mean.nc"),
        "std_path": str(NORM_STATS_PATH / "std.nc"),
        "input_variables": INPUT_VARIABLES,
        "target_variables": TARGET_VARIABLES,
        "normalize": True,
        "crop_divisor": 64,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        # "valid_ratio_threshold": 0.9,
        
        # Bounding Boxes 
        "bounding_box_norm": BOUNDING_BOX,
        "bounding_box_crop": SMALL_BOX,
        "force_square_grid": True,

        # Model Configuration
        "embed_dim": 196,
        "swin_depth": 5,
        "swin_window_size": 8,
        "swin_heads": 4,
        "temporal_hidden_dim": 128,
        "temporal_heads": 4,
        "temporal_depth": 4,
        "dropout": 0,
        "temporal_aggregation": "attention",
        "use_cnn_preprocessing": False,
        "use_time_encoding": False,
        "use_grid_encoding": False,
        "pos_emb_learnable": False,
        "residual_learning": True,
        "climatology_path": str(NORM_STATS_PATH / "mean.nc"),


        # Data Loading & Sequence
        "sequence_length": 24,
        "forecast_steps": 8,
        "input_resolution_hours": 1,
        "forecast_resolution_hours": 6,
        "batch_size": 44,
        "num_workers": 16,
        "patch_size": 2,
        "patch_stride": 2,

        # Training Configuration
        "lr": 5e-4,
        "weight_decay": 3e-5,
        "max_epochs": 100,
        "early_stopping_patience": 8,
         "warmup_epochs":3,
        # Logging
        "save_dir": SAVE_DATA_DIR,
        "checkpoint_dir": SCRATCH_DIR / "checkpoints",
        "run_id": run_id,
        "log_dir": log_dir,
        "pos_emb_cache_dir": str(pos_emb_cache_dir),
        "scratch_dir": SCRATCH_DIR,
        "output_dir": SCRATCH_DIR / "outputs",
        "optimizer_name":"AdamW",

        # Dates
        # # Short default dates for debug/sanity
        # # Default dates (short test span for debugging)
        # "train_start": datetime(2019, 8, 1, 0, 0),
        # "train_end": datetime(2019, 8, 7, 23, 0),
        
        # "val_start": datetime(2023, 8, 1, 0, 0),
        # "val_end": datetime(2023, 8,7, 23, 0),
        
        # "test_start": datetime(2024, 8, 1, 0, 0),
        # "test_end": datetime(2024, 8, 7, 23, 0),

        # "train_start": datetime(2022, 1, 1, 0, 0),
        # "train_end": datetime(2022, 1, 31, 23, 0),
        
        # "val_start": datetime(2023, 1, 1, 0, 0),
        # "val_end": datetime(2023, 1,31, 23, 0),
        
        # "test_start": datetime(2022, 1, 1, 0, 0),
        # "test_end": datetime(2022, 1, 31, 23, 0),
        

        "train_start": datetime(2018, 1, 1, 0, 0),
        "train_end": datetime(2022, 12, 31, 23, 0),
        
        "val_start": datetime(2023, 1, 1, 0, 0),
        "val_end": datetime(2023, 12, 31, 23, 0),
        
        "test_start": datetime(2024, 1, 1, 0, 0),
        "test_end": datetime(2024, 12, 31, 23, 0),
    }

    # Optional YAML override
    if yaml_path and yaml_path.exists():
        try:
            global yaml
            import yaml
            with open(yaml_path, "r") as f:
                override = yaml.safe_load(f)
            config.update(override)
            logger.info(f"🔁 Overwrote default config using: {yaml_path}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to load YAML overrides: {e}")

    return config
    
def update_config_from_dict(base_config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    config = base_config.copy()
    for k, v in overrides.items():
        if k in config:
            print(f"[🔁 Overwriting config['{k}']: {config[k]} → {v}")
            config[k] = v
        else:
            print(f"[⚠️ Ignoring unknown key: {k}]")
    return config