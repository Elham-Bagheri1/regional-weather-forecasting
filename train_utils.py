# train_utils.py

import torch
import psutil
from pytorch_lightning.callbacks import Callback
import xarray as xr
from pathlib import Path
from typing import Tuple, Optional, Union
import logging
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.simplefilter(action='ignore', category=UserWarning)

class MemoryUsageLogger(Callback):
    """
    Callback to log memory usage during training.
    Tracks both CPU and GPU memory usage.
    """
    def __init__(self, log_every_n_batches: int = 1):
        """
        Args:
            log_every_n_batches: How often to log memory usage
        """
        super().__init__()
        self.log_every_n_batches = log_every_n_batches
        self.batch_count = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """
        Log memory usage after each training batch.
        
        Args:
            trainer: The trainer instance
            pl_module: The Lightning module
            outputs: The outputs from the training step
            batch: The current batch
            batch_idx: The index of the current batch
        """
        try:
            self.batch_count += 1
            if self.batch_count % self.log_every_n_batches != 0:
                return

            # Get CPU memory usage
            mem = psutil.virtual_memory()
            peak_mem = mem.total - mem.available
            peak_mem_gb = peak_mem / (1024 ** 3)

            # Get GPU memory usage if available
            try:
                gpu_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
                gpu_mem_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
            except Exception as e:
                logger.warning(f"Failed to get GPU memory stats: {str(e)}")
                gpu_mem = 0.0
                gpu_mem_reserved = 0.0

            # Log metrics
            trainer.logger.log_metrics({
                "system/peak_ram_GB": peak_mem_gb,
                "system/max_gpu_mem_GB": gpu_mem,
                "system/max_gpu_mem_reserved_GB": gpu_mem_reserved
            }, step=trainer.global_step)

            # Print detailed memory summary
            logger.info(f"\n[📊 Memory Summary after batch {batch_idx}]")
            logger.info(f"CPU Memory: {peak_mem_gb:.2f} GB")
            logger.info(f"GPU Memory Allocated: {gpu_mem:.2f} GB")
            logger.info(f"GPU Memory Reserved: {gpu_mem_reserved:.2f} GB")
            
            # if torch.cuda.is_available():
            #     logger.info(torch.cuda.memory_summary())

            # Reset to track next peak cleanly
            torch.cuda.reset_peak_memory_stats()
            
        except Exception as e:
            logger.error(f"Failed to log memory usage: {str(e)}")
            # Don't raise to avoid interrupting training


