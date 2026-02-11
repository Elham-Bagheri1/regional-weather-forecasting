#data_loader_utils.py
import torch
import random
import numpy as np
import os
import warnings
import xarray as xr
from datetime import datetime, timedelta
from typing import Tuple, List, Optional, Dict, Any, Union
from pathlib import Path
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.utils.data._utils.collate import default_collate
from streaming_dataset import StreamingURMADataset

# ----------------------------------------------------------------------
# 🔪 Reproducibility
# ----------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# ----------------------------------------------------------------------
# 📀 Grid utility
# ----------------------------------------------------------------------
from config import BOUNDING_BOX, VALID_RATIO_THRESHOLD
import math

def get_grid_size_from_norm_stats(
    mean_nc_path: Union[str, Path],
    patch_size: int = 4,
    patch_stride: int = 4,
    bounding_box_crop: Optional[dict] = None,
    force_square_grid: bool = True,
    crop_divisor: int = 64,
) -> Tuple[int, int]:
    if not Path(mean_nc_path).exists():
        raise FileNotFoundError(f"Normalization stats file not found: {mean_nc_path}")
    if patch_size <= 0 or patch_stride <= 0:
        raise ValueError(f"Invalid patch parameters: size={patch_size}, stride={patch_stride}")

    try:
        ds = xr.load_dataset(mean_nc_path)
        var = list(ds.data_vars)[0]
        H, W = ds[var].shape

        if bounding_box_crop:
            lat_range = BOUNDING_BOX["max_lat"] - BOUNDING_BOX["min_lat"]
            lon_range = BOUNDING_BOX["max_lon"] - BOUNDING_BOX["min_lon"]
            crop_lat_range = bounding_box_crop["max_lat"] - bounding_box_crop["min_lat"]
            crop_lon_range = bounding_box_crop["max_lon"] - bounding_box_crop["min_lon"]

            H = int(H * (crop_lat_range / lat_range))
            W = int(W * (crop_lon_range / lon_range))

       
        H = (H // crop_divisor) * crop_divisor
        W = (W // crop_divisor) * crop_divisor


        if force_square_grid:
            side = max(H, W)
            side = ((side + crop_divisor - 1) // crop_divisor) * crop_divisor
            H = W = side

        Hs = (H - patch_size) // patch_stride + 1
        Ws = (W - patch_size) // patch_stride + 1

        print(f"[GridSize] Final grid (divisible by {crop_divisor}): {H}x{W} → patched: {Hs}x{Ws}")
        return (Hs, Ws)

    except Exception as e:
        raise RuntimeError(f"Failed to calculate grid size: {str(e)}")

def get_full_resolution_from_norm_stats(
    mean_nc_path: Union[str, Path],
    bounding_box_crop: Optional[dict] = None,
    force_square_grid: bool = False
) -> Tuple[int, int]:
    ds = xr.load_dataset(mean_nc_path)
    var = list(ds.data_vars)[0]
    H, W = ds[var].shape

    if bounding_box_crop:
        lat_range = BOUNDING_BOX["max_lat"] - BOUNDING_BOX["min_lat"]
        lon_range = BOUNDING_BOX["max_lon"] - BOUNDING_BOX["min_lon"]
        crop_lat_range = bounding_box_crop["max_lat"] - bounding_box_crop["min_lat"]
        crop_lon_range = bounding_box_crop["max_lon"] - bounding_box_crop["min_lon"]

        H = int(H * (crop_lat_range / lat_range))
        W = int(W * (crop_lon_range / lon_range))

    if force_square_grid:
        side = max(H, W)
        side = ((side + 63) // 64) * 64
        H = W = side
    else:
        H = ((H + 63) // 64) * 64
        W = ((W + 63) // 64) * 64

    return H, W

# ----------------------------------------------------------------------
# 🔀 Dataset Wrappers
# ----------------------------------------------------------------------
# def strict_collate_skip_none(batch: List[Any]) -> Any:
#     non_none = [b for b in batch if b is not None]
#     if not non_none:
#         print("[⚠️ BATCH] All samples were None — skipping batch.")
#         raise StopIteration("All items in batch were None. Skipping batch.")
#     return default_collate(non_none)

# def strict_collate_skip_none(batch):
#     non_none = [b for b in batch if b is not None]
#     if not non_none:
#         print("[⚠️ BATCH] All samples were None — skipping batch.")
#         raise StopIteration    # <— tells DataLoader “end of iterator” for this worker
#     return default_collate(non_none)
from datetime import datetime

def strict_collate_skip_none(batch):
    non_none = [b for b in batch if b is not None]
    if not non_none:
        # everything in this batch was invalid → skip it
        return None

    def recursive_collate(elems):
        elem_type = type(elems[0])
        if elem_type == datetime:
            return elems  # ✅ Let list of datetimes pass through
        elif isinstance(elems[0], dict):
            return {k: recursive_collate([d[k] for d in elems]) for k in elems[0]}
        elif isinstance(elems[0], (list, tuple)):
            return [recursive_collate(items) for items in zip(*elems)]
        else:
            return default_collate(elems)

    return recursive_collate(non_none)


# def strict_collate_skip_none(batch: List[Any]) -> Any:
#     non_none = [b for b in batch if b is not None]
#     if not non_none:
#         print("[⚠️ BATCH] All samples were None — skipping batch.")
#         # Instead of raising, return a dummy tensor
#         return None  # Or optionally a zeroed dummy batch if required
#     return default_collate(non_none)
# def strict_collate_skip_none(batch):
#     non_none = [b for b in batch if b is not None]
#     if not non_none:
#         print("[⚠️ BATCH] All samples were None — skipping batch.")
#         raise StopIteration    # <— tells DataLoader “end of iterator” for this worker
#     return default_collate(non_none)

# Global counter (optional, for monitoring)
# skipped_batches_counter = 0

# def strict_collate_skip_none(batch):
#     global skipped_batches_counter
#     non_none = [b for b in batch if b is not None]
#     if not non_none:
#         skipped_batches_counter += 1
#         print(f"[⚠️ BATCH] All samples were None — skipping batch. Total skipped so far: {skipped_batches_counter}")
#         return None
#     return default_collate(non_none)
import torch

def crop_to_box(tensor: torch.Tensor, crop_box: dict, lat0: float, lat1: float,
                lon0: float, lon1: float, divisor: int) -> torch.Tensor:
    """
    tensor: (C, H, W)
    crop_box: {"min_lat","max_lat","min_lon","max_lon"}
    lat0,lat1,lon0,lon1: the full-domain bounds (from BOUNDING_BOX)
    divisor: CROP_DIVISOR (64)
    """
    C, H, W = tensor.shape
    # build the lat/lon index vectors
    lat_idx = torch.linspace(lat0, lat1, steps=H, device=tensor.device)
    lon_idx = torch.linspace(lon0, lon1, steps=W, device=tensor.device)

    lat_mask = (lat_idx >= crop_box["min_lat"]) & (lat_idx <= crop_box["max_lat"])
    lon_mask = (lon_idx >= crop_box["min_lon"]) & (lon_idx <= crop_box["max_lon"])
    # if no point survives, force the center
    if lat_mask.sum()==0: lat_mask[H//2] = True
    if lon_mask.sum()==0: lon_mask[W//2] = True

    h_idx = lat_mask.nonzero(as_tuple=False).flatten()
    w_idx = lon_mask.nonzero(as_tuple=False).flatten()
    h0, h1 = int(h_idx[0]), int(h_idx[-1])+1
    w0, w1 = int(w_idx[0]), int(w_idx[-1])+1

    # square crop, then make divisible by divisor
    side = min(h1-h0, w1-w0)
    side = (side // divisor) * divisor
    h0 = max(0, (h0 + h1)//2 - side//2)
    w0 = max(0, (w0 + w1)//2 - side//2)

    return tensor[:, h0:h0+side, w0:w0+side]


class SkipNoneDataset(Dataset):
    def __init__(self, base_dataset: Dataset, max_attempts: int = 10):
        self.base = base_dataset
        self.max_attempts = max_attempts

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Any:
        attempts = 0
        while attempts < self.max_attempts:
            try:
                sample = self.base[idx]
                if sample is not None:
                    return sample
            except Exception as e:
                print(f"[⚠️ Retry] Failed to get sample {idx} due to: {str(e)}")
            idx = (idx + 1) % len(self.base)
            attempts += 1
        print(f"[⛔ Drop] Failed to find valid sample after {self.max_attempts} attempts. Skipping.")
        return None

# ----------------------------------------------------------------------
# 🧠 Dataset Splitting
# ----------------------------------------------------------------------
def split_dates(
    start_date: datetime,
    end_date: datetime,
    train_frac: float = 0.7,
    val_frac: float = 0.3
) -> Tuple[Tuple[datetime, datetime], Tuple[datetime, datetime], Tuple[datetime, datetime]]:
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be less than 1.0")
    if start_date >= end_date:
        raise ValueError("start_date must be before end_date")

    total_hours = int((end_date - start_date).total_seconds() / 3600)
    train_hours = int(total_hours * train_frac)
    val_hours = int(total_hours * val_frac)

    train_start = start_date
    train_end = train_start + timedelta(hours=train_hours - 1)
    val_start = train_end + timedelta(hours=1)
    val_end = val_start + timedelta(hours=val_hours - 1)
    test_start = val_end + timedelta(hours=1)

    return (train_start, train_end), (val_start, val_end), (test_start, end_date)

# ----------------------------------------------------------------------
# 📦 DataLoader Creator
# ----------------------------------------------------------------------
def get_dataloaders(
    config: Dict[str, Any],
    is_distributed: bool = False,
    run_id: Optional[str] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    fmt = config.get("datetime_format", "%Y-%m-%d %H")


def make_loader(start: datetime, end: datetime, shuffle: bool) -> DataLoader:
    ds = StreamingURMADataset(
        start_date       = start,
        end_date         = end,
        sequence_length  = config["sequence_length"],
        input_resolution_hours   = config.get("input_resolution_hours", 1),
        forecast_steps   = config["forecast_steps"],
        forecast_resolution_hours = config.get("forecast_resolution_hours", 1),
        normalize        = config.get("normalize", True),
        input_variables  = config["input_variables"],
        target_variables = config["target_variables"],
        crop_divisor     = config.get("crop_divisor", 64),
        mean_path        = config.get("mean_path"),
        std_path         = config.get("std_path"),
        verbose          = config.get("verbose", True),
        include_context  = True,
        run_id           = run_id,
        bounding_box_norm= config.get("bounding_box_norm"),
        bounding_box_crop= config.get("bounding_box_crop"),
        device           = config.get("device"),
    )
    ds = SkipNoneDataset(ds, max_attempts=3)

    if len(ds) < 10:
        raise RuntimeError(f"Too few valid samples ({len(ds)}) between {start} and {end}. Trial may be pruned.")

    loader_kwargs = dict(
        batch_size        = config.get("batch_size", 4),
        num_workers       = config.get("num_workers", 4),
        pin_memory        = True,
        persistent_workers= True,
        collate_fn        = strict_collate_skip_none,
        drop_last         = False,
    )

    if is_distributed and torch.distributed.is_initialized():
        sampler = DistributedSampler(ds, shuffle=shuffle)
        return DataLoader(ds, sampler=sampler, **loader_kwargs)
    else:
        return DataLoader(ds, shuffle=shuffle, **loader_kwargs)
    train_dates = (config.get("train_start"), config.get("train_end"))
    val_dates = (config.get("val_start"), config.get("val_end"))
    test_dates = (config.get("test_start"), config.get("test_end"))

    return (
        make_loader(*train_dates, shuffle=True),
        make_loader(*val_dates, shuffle=False),
        make_loader(*test_dates, shuffle=False)
    )

# ----------------------------------------------------------------------
# ⎯️ Resume-safe sampler
# ----------------------------------------------------------------------
class StatefulSampler(torch.utils.data.Sampler):
    def __init__(self, data_source: Dataset, shuffle: bool = False):
        self.data = data_source
        self.shuffle = shuffle
        self.init_index()

    def init_index(self) -> None:
        self.indices = torch.randperm(len(self.data)) if self.shuffle else torch.arange(len(self.data))
        self.data_counter = 0

    def __iter__(self) -> 'StatefulSampler':
        return self

    def __len__(self) -> int:
        return len(self.data)

    def __next__(self) -> int:
        if self.data_counter == len(self.data):
            self.init_index()
            raise StopIteration()
        ele = self.indices[self.data_counter]
        self.data_counter += 1
        return int(ele)

    def state_dict(self, dataloader_iter: Optional[Any] = None) -> Dict[str, Any]:
        prefetched_num = 0
        try:
            if dataloader_iter and dataloader_iter._num_workers > 0:
                batch_size = dataloader_iter._index_sampler.batch_size
                prefetched_num = (dataloader_iter._send_idx - dataloader_iter._rcvd_idx) * batch_size
        except Exception:
            pass
        return {
            "indices": self.indices,
            "data_counter": self.data_counter - prefetched_num,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.indices = state_dict["indices"]
        self.data_counter = state_dict["data_counter"]
