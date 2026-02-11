# train_pipeline.py
import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)
import os
import sys
from datetime import datetime
from pytorch_lightning.loggers import CSVLogger
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

from pathlib import Path
from datetime import datetime
import yaml
import torch
import shutil
import logging
import warnings
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from torch_ema import ExponentialMovingAverage
import gc
import optuna
import numpy as np
import random
import torch.backends.cudnn as cudnn
import psutil
from typing import Dict, Any, Optional

torch.set_float32_matmul_precision("medium")

# Suppress all warnings
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

from data_loader_utils import (
    SkipNoneDataset,
    strict_collate_skip_none,
    get_dataloaders,
    get_grid_size_from_norm_stats,
)
from streaming_dataset import StreamingURMADataset
from model_lightning import SwinInformerLightning
from train_utils import MemoryUsageLogger
from config_loader import load_config_from_yaml, parse_cli_overrides
from torchmetrics.functional import mean_absolute_error, mean_squared_error
from config import get_default_config, update_config_from_dict

# Suppress warnings
warnings.simplefilter(action='ignore', category=UserWarning)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def print_gpu_memory(label="[GPU MEMORY]"):
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() / 1024**2
    max_allocated = torch.cuda.max_memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    max_reserved = torch.cuda.max_memory_reserved() / 1024**2
    print(
        f"{label} Allocated: {allocated:.2f} MB | Max Allocated: {max_allocated:.2f} MB"
        f" | Reserved: {reserved:.2f} MB | Max Reserved: {max_reserved:.2f} MB",
        flush=True
    )


def print_gpu_info():
    if not torch.cuda.is_available():
        print("🚫 No GPUs available.")
        logging.info("🚫 No GPUs available.")
        return
    
    num_gpus = torch.cuda.device_count()
    msg = f"🖥️ Detected {num_gpus} GPU(s):"
    print(msg)
    logging.info(msg)
    
    for idx in range(num_gpus):
        props = torch.cuda.get_device_properties(idx)
        msg = (f"  - GPU {idx}: {props.name} | {props.total_memory / 1024**3:.1f} GB | "
               f"Compute Capability: {props.major}.{props.minor}")
        print(msg)
        logging.info(msg)


def print_cpu_memory(label="[CPU MEMORY]"):
    process = psutil.Process(os.getpid())
    mem_bytes = process.memory_info().rss
    mem_gb = mem_bytes / (1024**3)
    print(f"{label} Resident Memory: {mem_gb:.2f} GB", flush=True)

import torch

def log_gpu_stats(step_label=""):
    if not torch.cuda.is_available():
        print("[GPU] Not available")
        return
    for i in range(torch.cuda.device_count()):
        stats = torch.cuda.memory_stats(i)
        mem_alloc = torch.cuda.memory_allocated(i) / 1024**2
        mem_reserved = torch.cuda.memory_reserved(i) / 1024**2
        util = None
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = util.gpu
        except ImportError:
            gpu_util = "pynvml not installed"
        except Exception as e:
            gpu_util = str(e)
        finally:
            try:
                pynvml.nvmlShutdown()
            except: pass
        print(f"[GPU:{i}] {step_label} alloc: {mem_alloc:.1f}MB, reserved: {mem_reserved:.1f}MB, util: {gpu_util}%")

# def load_final_config() -> dict:
#     base_config = get_default_config()
    # try:
    #     yaml_path = Path("configs/base.yaml")
    #     if yaml_path.exists():
    #         with open(yaml_path, "r") as f:
    #             yaml_config = yaml.safe_load(f)
    #         base_config = update_config_from_dict(base_config, yaml_config)
    #     cli_overrides = parse_cli_overrides(sys.argv[1:], base_config)
    #     base_config = update_config_from_dict(base_config, cli_overrides)
    #     return base_config
    # except Exception as e:
    #     raise RuntimeError(f"Failed to load final config: {str(e)}")


def validate_config_for_window_size(config, input_hw=(768, 768)):
    try:
        H, W = input_hw
        patch_size = config["patch_size"]
        patch_stride = config["patch_stride"]
        swin_window_size = config["swin_window_size"]
        Hs = (H - patch_size) // patch_stride + 1
        Ws = (W - patch_size) // patch_stride + 1
        if Hs % swin_window_size != 0 or Ws % swin_window_size != 0:
            logger.warning(
                f"Projected shape: ({Hs}, {Ws}) not divisible by swin_window_size={swin_window_size}"
            )
            return False, (Hs, Ws)
        return True, (Hs, Ws)
    except KeyError as e:
        logger.error(f"Missing required configuration parameter: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Failed to validate configuration: {str(e)}")
        raise


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cudnn.deterministic = True
        cudnn.benchmark = False


def save_rng_state(save_dir: Path, run_id: str) -> None:
    rng_state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    }
    torch.save(rng_state, save_dir / f"{run_id}_rng_state.pt")


def load_rng_state(save_dir: Path, run_id: str) -> None:
    rng_state_path = save_dir / f"{run_id}_rng_state.pt"
    if rng_state_path.exists():
        rng_state = torch.load(rng_state_path)
        random.setstate(rng_state['python'])
        np.random.set_state(rng_state['numpy'])
        torch.set_rng_state(rng_state['torch'])
        if torch.cuda.is_available() and rng_state['cuda'] is not None:
            torch.cuda.set_rng_state(rng_state['cuda'])


def safe_validate(trainer, model, loader):
    try:
        result = trainer.validate(model, dataloaders=loader)
        if not result or "val_loss" not in result[0]:
            raise ValueError("val_loss not found in validation results.")
        return result
    except Exception as e:
        logger.warning(f"[Validation skipped] Reason: {e}")
        return [{"val_loss": None}]


def train(
    config: Dict[str, Any],
    return_score: bool = False,
    hpo_mode: bool = False,
    save_config: bool = True,
    trial: optuna.Trial = None, 
) -> Optional[float]:
    # Reproducibility
    set_seed(config.get('seed', 42))

    # Directories
    run_id = config.get("run_id", datetime.now().strftime("%Y%m%d_%H%M%S"))
    config["run_id"] = run_id
    output_dir = Path(config["scratch_dir"]) / "outputs"  # still global
    checkpoint_dir = Path(config["scratch_dir"]) / "checkpoints" / run_id  # 🔥 with run_id
    log_dir = Path(config["log_dir"]) / run_id  # 🔥 with run_id

    log_dir.mkdir(parents=True, exist_ok=True)
    config["log_dir"] = str(log_dir)

    # now that log_dir & run_id exist, create our CSVLogger
    csv_logger = CSVLogger(
        save_dir = config["log_dir"],   # e.g. "logs/20250512_123456"
        name     = ""                   # puts metrics.csv directly under that folder
    )

    checkpoint_dir = Path(config["scratch_dir"]) / "checkpoints" / run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config["checkpoint_dir"] = str(checkpoint_dir)

    for p in [checkpoint_dir, output_dir, log_dir]: p.mkdir(parents=True, exist_ok=True)
    config["output_dir"] = str(output_dir)

    # Save config & RNG
    if save_config:
        with open(checkpoint_dir  / f"{run_id}_config.yaml", 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        save_rng_state(checkpoint_dir , run_id)

    # DataLoaders (original logic)
    train_loader, val_loader, test_loader = get_dataloaders(config)
    print_gpu_memory("[📊 After Dataloader Init]")
    log_gpu_stats("After Dataloader Init")
    # Compute grid & pixel sizes
    Hs, Ws = get_grid_size_from_norm_stats(
        mean_nc_path=config["mean_path"],
        patch_size=config["patch_size"],
        patch_stride=config["patch_stride"],
        bounding_box_crop=config.get("bounding_box_crop"),
        force_square_grid=config.get("force_square_grid", True)
    )
    input_hw = ((Hs - 1) * config["patch_stride"] + config["patch_size"],
                (Ws - 1) * config["patch_stride"] + config["patch_size"])
    is_valid, (Hs, Ws) = validate_config_for_window_size(config, input_hw=input_hw)
    if not is_valid:
        print(f"[PRUNE] Projected shape: ({Hs}, {Ws}) not divisible by swin_window_size={config['swin_window_size']}")
        raise optuna.exceptions.TrialPruned()
    config["grid_size"] = (Hs, Ws)
    config["pixel_size"] = input_hw

    # Norm stats copy
    stats_dir = output_dir / "norm_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    mean_dest, std_dest = stats_dir / "mean.nc", stats_dir / "std.nc"
    try:
        if Path(config["mean_path"]).resolve() != mean_dest.resolve(): shutil.copy(config["mean_path"], mean_dest)
        if Path(config["std_path"]).resolve() != std_dest.resolve(): shutil.copy(config["std_path"], std_dest)
    except Exception as e:
        logger.warning(f"[Skip Copy] Failed to copy norm files: {e}")
    config["mean_path"], config["std_path"] = mean_dest, std_dest

    # Model init
    torch.cuda.reset_max_memory_allocated()
    model = SwinInformerLightning(config)
    print_gpu_memory("[📊 After Model Initialization]")
    log_gpu_stats("After Dataloader Init")

    # EMA callback
    ema = ExponentialMovingAverage(model.parameters(), decay=0.999)
    class EMAUpdateCallback(pl.Callback):
        def on_after_backward(self, trainer, pl_module): ema.update()

    # Callbacks
    checkpoint_cb = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="val-{val_loss:.4f}-step-{step:06d}",
        save_top_k=-1,
        every_n_train_steps=10,
        save_on_train_epoch_end=False
    )
    best_cb = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True
    )
    
    earlystop_cb = EarlyStopping(
        monitor="val_loss",
        patience=config.get("early_stopping_patience", 3),
        mode="min",
        verbose=True,
        strict=False
    )
    
    epoch_ckpt_cb = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="epoch-{epoch:03d}",
        save_top_k=-1,
        every_n_epochs=1
    )


    # logger_obj = CSVLogger(save_dir=str(log_dir), name="logs")  # name='logs' to avoid redundancy

    from pytorch_lightning.callbacks import RichProgressBar
    from pytorch_lightning.callbacks import GPUStatsMonitor


    # translate fraction → epochs
    config["warmup_epochs"]=      int(config.get("warmup_epochs", 0.0) )

    trainer = pl.Trainer(
        num_sanity_val_steps=0,
        max_epochs=config.get("max_epochs", 10),
        accelerator="gpu",
        devices="auto",
        strategy="ddp_find_unused_parameters_true",
        precision="16-mixed",
        logger     = csv_logger,
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        callbacks=[RichProgressBar(), checkpoint_cb, best_cb, earlystop_cb, MemoryUsageLogger(), EMAUpdateCallback(),epoch_ckpt_cb,GPUStatsMonitor()],
        enable_progress_bar=True,
        enable_model_summary=True,
        fast_dev_run=False,
        accumulate_grad_batches=24,
    )


    # === Check if checkpoint exists for this run
    checkpoint_dir = Path(config["scratch_dir"]) / "checkpoints" / config["run_id"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    resume_path = checkpoint_dir / "last.ckpt"
    ckpt_arg = None

    print(f"[🧠 RUN_ID]: {run_id}")
    print(f"[📝 Logs at]: {log_dir}")
    print(f"[💾 Checkpoints at]: {checkpoint_dir}")

    if not hpo_mode and resume_path.exists() and resume_path.stat().st_size > 0:
        try:
            ckpt = torch.load(resume_path, map_location="cpu")
            model_state_dict = ckpt.get("state_dict", {})
            model_keys = set(model.state_dict().keys())
            ckpt_keys = set(model_state_dict.keys())
    
            compatible = all(
                k in model.state_dict() and model.state_dict()[k].shape == v.shape
                for k, v in model_state_dict.items()
            )
    
            if model_keys == ckpt_keys and compatible:
                ckpt_arg = str(resume_path)
                logger.info(f"[🔁] Resuming from checkpoint: {resume_path}")
            else:
                logger.warning("[⚠️] Checkpoint state dict mismatch or shape mismatch — skipping resume.")
        except Exception as e:
            logger.warning(f"[⚠️] Failed to load checkpoint for resume: {e}")

    else:
        print(f"🆕 [NEW RUN] No previous checkpoint found for run_id={config['run_id']}. Starting fresh.")


    # ─── DEBUG: one batch shapes ─────────────────────────────
    try:
        batch = next(iter(train_loader))
    except StopIteration:
        print("⚠️ train_loader is empty!")
        raise
    
    # if your DataLoader returns dicts:
    if isinstance(batch, dict):
        for k,v in batch.items():
            if hasattr(v, "shape"):
                print(f"  {k:12s}.shape = {tuple(v.shape)}")
    # if it returns tuples/lists:
    else:
        for idx, v in enumerate(batch):
            if hasattr(v, "shape"):
                print(f"  batch[{idx:2d}].shape = {tuple(v.shape)}")
    print("──────────────────────────────────────────────────────\n", flush=True)
    # ───────────────────────────────────────────────────────────


    # === Fit
    try:
        trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_arg)
    except Exception as e:
        logger.error(f"Trainer crashed: {e}. Saving emergency checkpoint.")
        emergency_path = checkpoint_dir / f"{config['run_id']}_emergency.ckpt"
        trainer.save_checkpoint(emergency_path)
        raise
    
    
    if hpo_mode and best_cb.best_model_path:
        trainer.save_checkpoint(checkpoint_dir / "fallback_best.ckpt")


    # Validation & pruning
    val_result = safe_validate(trainer, model, val_loader)

    # 1. Catch failed/invalid validation and prune ASAP
    if hpo_mode and (not val_result or val_result[0].get("val_loss") is None):
        raise optuna.TrialPruned()
    
    # 2. Intermediate pruning (stepwise) with real val_loss
    if hpo_mode and trial is not None:
        val_loss = val_result[0]["val_loss"] if val_result and "val_loss" in val_result[0] else None
        trial.report(val_loss, step=trainer.current_epoch if hasattr(trainer, "current_epoch") else 0)
        if trial.should_prune():
            print(f"[PRUNE] Trial {trial.number} pruned at epoch {trainer.current_epoch}")
            raise optuna.TrialPruned(f"Trial pruned at epoch {trainer.current_epoch}")

    # Test-time inference
    if not hpo_mode and test_loader is not None:
        if best_cb.best_model_path and Path(best_cb.best_model_path).exists():
            model = SwinInformerLightning(config)
            best_ckpt = torch.load(best_cb.best_model_path, map_location="cpu")
            model.load_state_dict(best_ckpt["state_dict"])
            model = model.cuda() if torch.cuda.is_available() else model.cpu()
            ema = ExponentialMovingAverage(model.parameters(), decay=0.999)   # <== recreate EMA here!
            print(f"[✅] Loaded best model checkpoint from: {best_cb.best_model_path}")
        else:
            print("[⚠️] No best checkpoint found, using latest model.")


        print("\n[✅ Inference with EMA weights]")
        with torch.no_grad():
            ema.store(model.parameters()); ema.copy_to(model.parameters())
            trainer.test(model, test_loader, verbose=True)
            torch.save(model.last_test_outputs, output_dir / "predictions_ema.pt")
        ema.restore(model.parameters())
        print("\n[🔁 Inference with RAW weights]")
        with torch.no_grad():
            trainer.test(model, test_loader, verbose=True)
            torch.save(model.last_test_outputs, output_dir / "predictions_raw.pt")
    elif hpo_mode:
        print("[⏩ HPO mode: skipping test-time inference]")

    # Final saves & cleanup
    torch.save(model.state_dict(), checkpoint_dir / "final_model.pt")
    torch.save(torch.random.get_rng_state(), checkpoint_dir / "final_rng_state.pt")
    if torch.cuda.is_available(): torch.cuda.empty_cache(); gc.collect()
    if return_score:
        return val_result[0]["val_loss"]

def main() -> None:
    try:
        config = get_default_config(run_mode="train")

        # === Generate or extend run_id safely ===
        base_run_id = config.get("run_id", datetime.now().strftime("%Y%m%d_%H%M%S"))
        timestamp_suffix = datetime.now().strftime("%H%M%S")
        run_id = f"{base_run_id}_{timestamp_suffix}"
        config["run_id"] = run_id

        # === Log directory ===
        from pathlib import Path
        log_dir = Path(config["log_dir"]) / run_id
        log_dir.mkdir(parents=True, exist_ok=True)

        # === Redirect stdout/stderr ===
        stdout_path = log_dir / f"{run_id}_stdout.txt"
        sys.stdout = open(stdout_path, "a")  # <-- APPEND mode
        sys.stderr = sys.stdout

        # === Setup Rotating File Logger ===
        from logging.handlers import RotatingFileHandler
        log_file = log_dir / f"{run_id}.log"
        file_handler = RotatingFileHandler(log_file, mode="a", maxBytes=10_000_000, backupCount=3)
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)

        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)

        # === System info ===
        from multiprocessing import cpu_count
        num_cpus = cpu_count(); num_gpus = torch.cuda.device_count()
        config["num_workers"] = max(int(num_cpus * 0.9), 16 * num_gpus)
        print(f"🧠 CPU cores: {num_cpus}, 🖥️ GPUs: {num_gpus}, 🧵 num_workers set to: {config['num_workers']}", flush=True)
        print_gpu_info()

        train(config)
        sys.stdout.close()

    except Exception as e:
        logger.error(f"Error in main: {str(e)}")
        sys.exit(1)

# def main() -> None:
#     try:
#         config = get_default_config(run_mode="train")
        
#         from multiprocessing import cpu_count
#         num_cpus = cpu_count(); num_gpus = torch.cuda.device_count()
#         config["num_workers"] = max(int(num_cpus * 0.9), 16 * num_gpus)
#         print(f"🧠 CPU cores: {num_cpus}, 🖥️ GPUs: {num_gpus}, 🧵 num_workers set to: {config['num_workers']}", flush=True)
#         print_gpu_info() 
        
#         train(config)
#     except Exception as e:
#         logger.error(f"Error in main: {str(e)}")
#         sys.exit(1)

if __name__ == "__main__":
    main()
