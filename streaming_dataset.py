# streaming_dataset.py
import os
import torch
import numpy as np
import xarray as xr
from torch.utils.data import Dataset
from datetime import datetime, timedelta
from pathlib import Path
from herbie import Herbie
import warnings
from config import *
from logger import get_logger
from typing import List, Dict

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

VALID_RATIO_THRESHOLD = 0.9
EARLY_NAN_THRESHOLD = 0.6
CROP_DIVISOR = 64

# =============================================================================
# LOGGING
# =============================================================================
skipped_logger = get_logger("skipped", logfile=NORM_STATS_PATH / "streaming_skipped.log")
streaming_logger = get_logger("streaming")

# =============================================================================
# HELPERS
# =============================================================================
def crop_to_divisible(tensor: torch.Tensor, divisor: int) -> torch.Tensor:
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    _, H, W = tensor.shape
    new_H = (H // divisor) * divisor
    new_W = (W // divisor) * divisor
    return tensor[:, :new_H, :new_W]

def fill_nans_with_spatial_mean(da: xr.DataArray) -> xr.DataArray:
    return da.fillna(da.mean(skipna=True))

# =============================================================================
# NORMALIZER
# =============================================================================
class Normalizer:
    def __init__(self, mean_path: Path, std_path: Path):
        self.mean_ds = xr.load_dataset(mean_path)
        self.std_ds = xr.load_dataset(std_path)
        self.cached_mean = {}
        self.cached_std = {}

    def normalize(self, tensor: torch.Tensor, variables: list) -> torch.Tensor:
        out = []
        for i, var in enumerate(variables):
            x = tensor[:, i, :, :]
            if var not in self.cached_mean:
                self.cached_mean[var] = torch.tensor(self.mean_ds[var].values, dtype=torch.float32)
                self.cached_std[var]  = torch.tensor(self.std_ds[var].values, dtype=torch.float32)
                self.cached_std[var][self.cached_std[var] < 1e-5] = 1.0

            mean = self.cached_mean[var].to(x.device)
            std  = self.cached_std[var].to(x.device)
            x = (x - mean) / std
            out.append(x.unsqueeze(1))
        return torch.cat(out, dim=1)

    def inverse(self, tensor: torch.Tensor, variables: list) -> torch.Tensor:
        B, S, V, H, W = tensor.shape
        out = []
        for i in range(V):
            var = variables[i]
            x = tensor[:, :, i, :, :]
            mean = self.cached_mean.get(var)
            std = self.cached_std.get(var)
            if mean is None:
                mean = torch.tensor(self.mean_ds[var].values, dtype=torch.float32)
                std = torch.tensor(self.std_ds[var].values, dtype=torch.float32)
                std[std < 1e-5] = 1.0
                self.cached_mean[var] = mean
                self.cached_std[var] = std
            mean = mean.to(x.device)
            std = std.to(x.device)
            x = x * std + mean
            out.append(x.unsqueeze(2))
        return torch.cat(out, dim=2)

# =============================================================================
# STREAMING DATASET
# =============================================================================
class StreamingURMADataset(Dataset):
    def __init__(
        self,
        start_date: datetime,
        end_date: datetime,
        sequence_length: int,
        input_resolution_hours: int = 1,
        forecast_steps: int = 1,
        forecast_resolution_hours: int = 1,
        normalize: bool = True,
        input_variables=INPUT_VARIABLES,
        target_variables=TARGET_VARIABLES,
        crop_divisor: int = CROP_DIVISOR,
        mean_path=None,
        std_path=None,
        bounding_box_norm=None,
        bounding_box_crop=None,
        verbose: bool = True,
        include_context: bool = True,
        device=None,
        run_id: str = None,
        delete_downloaded_files: bool = False
    ):
        self.bounding_box = bounding_box_norm or BOUNDING_BOX
        self.bounding_box_crop = bounding_box_crop
        self.min_lat = self.bounding_box["min_lat"]
        self.max_lat = self.bounding_box["max_lat"]
        self.min_lon = self.bounding_box["min_lon"]
        self.max_lon = self.bounding_box["max_lon"]

        self.start_date = start_date
        self.end_date = end_date
        self.seq_len = sequence_length
        self.input_resolution_hours = input_resolution_hours
        self.forecast_steps = forecast_steps
        self.forecast_resolution_hours = forecast_resolution_hours
        self.normalize = normalize
        self.input_variables = input_variables
        self.target_variables = target_variables
        self.crop_divisor = crop_divisor
        self.verbose = verbose
        self.include_context = include_context
        self.device = device
        self.run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.delete_downloaded_files = delete_downloaded_files

        if self.normalize:
            self.normalizer = Normalizer(mean_path or MEAN_NC, std_path or STD_NC)

        # ─── first build your time‐index of (input, target) lists ───
        self.data_index: List[Dict] = []
        t = self.start_date
        while t + timedelta(
            hours=(self.seq_len - 1) * self.input_resolution_hours +
                  (self.forecast_steps - 1) * self.forecast_resolution_hours
        ) <= self.end_date:
            forecast_start = t + timedelta(hours=self.seq_len * self.input_resolution_hours)
            self.data_index.append({
                'input':  [t + timedelta(hours=i * self.input_resolution_hours) for i in range(self.seq_len)],
                'target': [forecast_start + timedelta(hours=i * self.forecast_resolution_hours)
                           for i in range(self.forecast_steps)]
            })
            t += timedelta(hours=1)
        
        # ─── now derive the post‐crop spatial H,W by peeking at one raw sample ───
        bb = self.bounding_box_crop or self.bounding_box
        lat0, lat1 = bb["min_lat"], bb["max_lat"]
        lon0, lon1 = bb["min_lon"], bb["max_lon"]
        
        # load and normalize & crop exactly the same way you will in __getitem__
        first_ts = self.data_index[0]["input"][0]
        sample = self._load_tensor(first_ts, self.input_variables)       # [V, H_full, W_full]
        if sample is None:
            raise RuntimeError("Cannot build lat/lon grid: first sample is invalid")
        
        # if you’ll normalize & then crop:
        if self.normalize:
            sample = self.normalizer.normalize(sample.unsqueeze(0), self.input_variables).squeeze(0)
        if self.bounding_box_crop:
            sample = self._crop_tensor_after_normalization(
                sample.unsqueeze(0), self.bounding_box_crop, self.input_variables
            ).squeeze(0)
        
        _, H, W = sample.shape
        
        # ───── now build a MIN–MAX‐scaled lat/lon grid in [0,1] ─────
        lat = torch.linspace(lat0, lat1, steps=H)
        lon = torch.linspace(lon0, lon1, steps=W)
        lat = (lat - lat0) / (lat1 - lat0)           # → [0,1]
        lon = (lon - lon0) / (lon1 - lon0)
        lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
        
        latlon = torch.stack([lat_grid, lon_grid], dim=-1)  # [H,W,2]
        # finally keep a batch‐prepended version so your model sees “[B,1,H,W,2]”
        self.latlon_grid = latlon.unsqueeze(0).unsqueeze(0)
        

        streaming_logger.info(
            f"Dataset initialized with {len(self)} samples from {start_date} to {end_date}"
        )
        streaming_logger.info(f"Variables: inputs={input_variables}, targets={target_variables}")

    def _load_tensor(self, dt: datetime, variables: list) -> torch.Tensor | None:
        try:
            h = Herbie(
                dt, model="urma", product="anl", fxx=0,
                priority=["cache", "aws"], save_dir=SAVE_DATA_DIR,
                custom_template="urma/{date:%Y%m%d}/urma2p5.t{date:%Hz}.2dvaranl_ndfd.grb2_wexp",
                index_file="urma/{date:%Y%m%d}/urma2p5.t{date:%Hz}.2dvaranl_ndfd.grb2_wexp.idx"
            )
            ds_list = h.xarray()
            ds = xr.merge(ds_list if isinstance(ds_list, list) else [ds_list], compat="override")

            lat = ds.latitude
            lon = xr.where(ds.longitude > 180, ds.longitude - 360, ds.longitude)
            mask = (
                (lat >= self.min_lat) & (lat <= self.max_lat) &
                (lon >= self.min_lon) & (lon <= self.max_lon)
            )
            y_idx, x_idx = np.where(mask.values)
            if not len(y_idx):
                skipped_logger.info(f"{dt} - No valid spatial region")
                return None
            min_y, max_y = y_idx.min(), y_idx.max()
            min_x, max_x = x_idx.min(), x_idx.max()

            slices = []
            for var in variables:
                if var not in ds:
                    skipped_logger.info(f"{dt} - Variable {var} not found, skipping")
                    return None
                arr = ds[var].astype(np.float32)[min_y:max_y+1, min_x:max_x+1]
                early_nan_frac = np.isnan(arr).sum().item() / arr.size
                if early_nan_frac > EARLY_NAN_THRESHOLD:
                    skipped_logger.info(f"{dt} - Variable {var} has {early_nan_frac:.2%} NaNs (early), skipping")
                    return Nones
                slices.append(torch.from_numpy(arr.values))

            if self.delete_downloaded_files:
                for attr in ("grib", "idx"):
                    path = getattr(h, attr, None)
                    if path and Path(path).exists(): Path(path).unlink()

            # stack variables and ensure divisible
            raw = torch.stack([crop_to_divisible(s.unsqueeze(0), self.crop_divisor).squeeze(0) for s in slices], dim=0)
            return raw

        except Exception as e:
            skipped_logger.info(f"{dt} - Exception: {e}")
            return None
            
        finally:
            if self.delete_downloaded_files and h is not None:
                for attr in ("grib", "idx"):
                    path = getattr(h, attr, None)
                    if path and Path(path).exists():
                        Path(path).unlink()

    def _crop_tensor_after_normalization(
        self, tensor: torch.Tensor, crop_box: dict, variables: list
    ) -> torch.Tensor:
        B, T, V, H, W = tensor.shape if tensor.dim() == 5 else (1,) + tensor.shape
        lat_idx = torch.linspace(self.bounding_box["min_lat"], self.bounding_box["max_lat"], steps=H)
        lon_idx = torch.linspace(self.bounding_box["min_lon"], self.bounding_box["max_lon"], steps=W)
        lat_mask = (lat_idx >= crop_box["min_lat"]) & (lat_idx <= crop_box["max_lat"])
        lon_mask = (lon_idx >= crop_box["min_lon"]) & (lon_idx <= crop_box["max_lon"])
        if lat_mask.sum()==0: lat_mask[H//2]=True
        if lon_mask.sum()==0: lon_mask[W//2]=True
        h_idx = lat_mask.nonzero()[0]; w_idx = lon_mask.nonzero()[0]
        h0, h1 = h_idx[0].item(), h_idx[-1].item()+1
        w0, w1 = w_idx[0].item(), w_idx[-1].item()+1
        side = min(h1-h0, w1-w0); side=(side//CROP_DIVISOR)*CROP_DIVISOR
        h0 = max(0, (h0+h1)//2 - side//2); w0 = max(0, (w0+w1)//2 - side//2)
        cropped = tensor[..., h0:h0+side, w0:w0+side]
        return cropped

    def __getitem__(self, idx: int):
        if not hasattr(self, 'failed_indices'): self.failed_indices=set()
        if idx in self.failed_indices: return None
        attempts=0
        while attempts<10:
            rec=self.data_index[idx]; x_seq=[]; y_seq=[]; failed=False
            for t in rec['input']:
                raw=self._load_tensor(t, self.input_variables)
                if raw is None: failed=True; break
                x_seq.append(raw)
            if failed: idx=(idx+1)%len(self); attempts+=1; continue
            for t in rec['target']:
                raw=self._load_tensor(t, self.target_variables)
                if raw is None: failed=True; break
                y_seq.append(raw)
            if failed: idx=(idx+1)%len(self); attempts+=1; continue

            x=torch.stack(x_seq)  # (S,V,H,W)
            y=torch.stack(y_seq)
            if self.normalize:
                x=self.normalizer.normalize(x.unsqueeze(0), self.input_variables).squeeze(0)
                y=self.normalizer.normalize(y.unsqueeze(0), self.target_variables).squeeze(0)

            if self.bounding_box_crop:
                x=self._crop_tensor_after_normalization(x.unsqueeze(0), self.bounding_box_crop, self.input_variables).squeeze(0)
                y=self._crop_tensor_after_normalization(y.unsqueeze(0), self.bounding_box_crop, self.target_variables).squeeze(0)
            
                # post-crop nan check & fill
                def post_process(tensor, name):
                    nan_frac = torch.isnan(tensor).sum().item()/tensor.numel()
                    if 1-nan_frac<VALID_RATIO_THRESHOLD:
                        skipped_logger.info(f"Post-crop {name} has {nan_frac:.2%} NaNs, skipping")
                        return None
                    for v in range(tensor.shape[0]):
                        chan=tensor[v]; mask=torch.isnan(chan)
                        if mask.any(): chan[mask]=torch.nanmean(chan)
                        tensor[v]=chan
                    return tensor

                x=post_process(x, "inputs")
                if x is None: attempts+=1; idx=(idx+1)%len(self); continue
                y=post_process(y, "targets")
                if y is None: attempts+=1; idx=(idx+1)%len(self); continue

            # After all processing
            if x is None:
                print(f"[⚠️] {timestamp}: Tensor is None after processing")
                return None
            
            if not isinstance(x, torch.Tensor):
                print(f"[⚠️] {timestamp}: Not a tensor after processing, got {type(x)}")
                return None
            
            if x.isnan().all():
                print(f"[⚠️] {timestamp}: Tensor is all NaNs after processing!")
                return None
            
            if min(x.shape) <= 1:
                print(f"[⚠️] {timestamp}: Tensor has tiny dimension {x.shape}")
                return None
            print(x.shape)

            if self.device:
                x=x.to(self.device); y=y.to(self.device)

            context: Dict[str,Any] = {}


            if self.include_context:
                context['latlon_grid'] = self.latlon_grid.to(x.device)


            return (x, y, context)    if self.include_context else (x, y)

        self.failed_indices.add(idx)
        skipped_logger.info(f"Sample {idx} blacklisted after 10 attempts")
        return None

    def __len__(self):
        return len(self.data_index)

