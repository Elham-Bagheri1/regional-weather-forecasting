# model_lightning.py
import torch
import pytorch_lightning as pl
from torchmetrics.functional import mean_squared_error, mean_absolute_error
from model import SwinInformerCrossAttn
from typing import Dict, Any, Tuple, Optional
import logging
import warnings
import os
from pathlib import Path
import torch.nn.functional as F
from datetime import datetime
import json
import math
import gzip
from datetime import datetime, timedelta



# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.simplefilter(action='ignore', category=UserWarning)


def save_structured_forecast(
    preds: torch.Tensor,            # shape: [T, B, C, H, W]
    timestamps: list[str],          # list of ISO timestamps length T
    forecast_resolution_hours: int, # e.g. 6
    output_root: Path,
    batch_idx: int
):
    """
    Creates a folder per target time, subfolder per lead, and saves each sample.
    """
    for t, ts_str in enumerate(timestamps):
        # parse the target time and compute lead
        target_dt = datetime.fromisoformat(ts_str)
        lead_hours = t * forecast_resolution_hours
        forecast_init = target_dt - timedelta(hours=lead_hours)
        init_str = forecast_init.strftime("%Y%m%d%H")
        lead_str = f"lead{lead_hours:02d}"

        # e.g. structured_test_outputs/forecast_init2024010100/lead06/
        out_dir = output_root / f"forecast_init{init_str}" / lead_str
        out_dir.mkdir(parents=True, exist_ok=True)

        # save each item in the batch
        for b in range(preds.shape[1]):
            fname = f"{target_dt.strftime('%Y%m%d%H')}_b{b}.pt"
            torch.save(preds[t, b], out_dir / fname)

def save_structured_groundtruth(
    truths: torch.Tensor,          # shape [T, B, C, H, W]
    timestamps: list[str],         # length T
    output_root: Path,
    batch_idx: int
):
    """
    Save each ground truth target in parallel to the forecasts.
    """
    for t, ts_str in enumerate(timestamps):
        target_dt = datetime.fromisoformat(ts_str)
        ts_folder = target_dt.strftime("%Y%m%d%H")

        out_dir = output_root / "ground_truth" / ts_folder
        out_dir.mkdir(parents=True, exist_ok=True)

        # one file per sample in batch
        for b in range(truths.shape[1]):
            fname = f"{ts_folder}_b{b}.pt"
            torch.save(truths[t, b].cpu(), out_dir / fname)

class SwinInformerLightning(pl.LightningModule):
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the SwinInformer model with PyTorch Lightning wrapper.
        
        Args:
            config: Dictionary containing model configuration parameters
        """
        super().__init__()
        self.save_hyperparameters(config)
        device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.model_device = device

        try:
            self.model = SwinInformerCrossAttn(
                spatial_in_channels     = len(config["input_variables"]),
                temporal_input_steps    = config["sequence_length"],
                embed_dim               = config["embed_dim"],
                swin_depth              = config["swin_depth"],
                swin_window_size        = config["swin_window_size"],
                swin_heads              = config["swin_heads"],
                temporal_hidden_dim     = config["temporal_hidden_dim"],
                temporal_heads          = config["temporal_heads"],
                temporal_depth          = config["temporal_depth"],
                dropout                 = config["dropout"],
                forecast_steps          = config["forecast_steps"],
                output_channels         = len(config["target_variables"]),
                temporal_aggregation    = config.get("temporal_aggregation", "attention"),
                grid_size    = config["pixel_size"],   
                pixel_size   = config["grid_size"],
                patch_size              = config.get("patch_size", 4),
                patch_stride            = config.get("patch_stride", 4),
            )
            
            # Move model to appropriate device
            self.to(device)
            
        except KeyError as e:
            logger.error(f"Missing required configuration parameter: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize model: {str(e)}")
            raise

        self.criterion = torch.nn.MSELoss()
        self.last_test_outputs = None
        self.test_outputs_dir = None
        self.validation_outputs = []
        self.test_outputs = []
        logger.info(f"Model initialized on device: {device}")

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """
        Save additional information with the checkpoint.
        
        Args:
            checkpoint: Dictionary to save additional information
        """
        checkpoint['last_test_outputs'] = None #self.last_test_outputs
        checkpoint['validation_outputs'] = []#self.validation_outputs
        checkpoint['test_outputs'] = []#self.test_outputs
        logger.info("Saved additional model state to checkpoint")

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """
        Load additional information from the checkpoint.
        
        Args:
            checkpoint: Dictionary containing saved information
        """
        self.last_test_outputs = None#checkpoint.get('last_test_outputs')
        self.validation_outputs = []#checkpoint.get('validation_outputs', [])
        self.test_outputs = []#checkpoint.get('test_outputs', [])
        logger.info("Loaded additional model state from checkpoint")

    # def on_validation_epoch_end(self) -> None:
    #     """Save validation outputs at the end of each validation epoch."""
    #     if self.validation_outputs:
    #         output_path = Path(self.logger.log_dir) / "validation_outputs" / f"epoch_{self.current_epoch:03d}.pt"
    #         output_path.parent.mkdir(parents=True, exist_ok=True)
    #         # convert each batch’s predictions/targets to half before saving
    #         for rec in self.validation_outputs:
    #             rec['predictions'] = rec['predictions'].half()
    #             rec['targets']     = rec['targets'].half()
    #         torch.save(self.validation_outputs, output_path)

    #         logger.info(f"Saved validation outputs for epoch {self.current_epoch} to {output_path}")
    #         self.validation_outputs = []  # Clear after saving

    def on_test_epoch_end(self) -> None:
        for i, d in enumerate(self.test_outputs):
            if "predictions" not in d:
                print(f"[❌] Missing 'predictions' at index {i}")
            elif d["predictions"] is None:
                print(f"[❌] None prediction at index {i}")
            else:
                print(f"[✔️] Prediction {i} shape: {d['predictions'].shape}")

        if not self.test_outputs:
            return
    
        # Save logs in the usual place:
        log_dir = Path(self.logger.log_dir)
        
        # But save all the heavy .pt.gz to scratch:
        data_dir = Path(self.hparams["scratch_dir"]) / "test_outputs" / f"predictions_{self.hparams['run_id']}"
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # … later, when you write:
        out_path = data_dir / "predictions_full.pt.gz"

    
        try:
            # Stack predictions and targets
            preds = torch.cat([d["predictions"] for d in self.test_outputs], dim=0).contiguous()
            targets = torch.cat([d["targets"] for d in self.test_outputs], dim=0).contiguous()
    
            if preds.ndim == 4:
                preds = preds.unsqueeze(1)
                targets = targets.unsqueeze(1)
            elif preds.ndim != 5:
                logger.warning(f"[on_test_epoch_end] Unexpected preds shape: {preds.shape}")
                return
    
            # Collect timestamps (stringified)
            timestamps_raw = [d.get("timestamps") for d in self.test_outputs]
            timestamps_str = [
                [t.strftime("%Y%m%d%H") if isinstance(t, datetime) else str(t) for t in ts]
                if isinstance(ts, list) else [] for ts in timestamps_raw
            ]
    
            # Convert to half
            preds = preds.half()
            targets = targets.half()

            preds = preds.contiguous()
            targets = targets.contiguous()


            # Save stacked predictions, targets, timestamps
            out_path = data_dir   / "predictions_full.pt.gz"
            with gzip.open(out_path, "wb") as f:
                torch.save({
                    "predictions": preds,      # already .half()
                    "targets":     targets,    # already .half()
                    "timestamps":  timestamps_str
                }, f)
            
            logger.info(f"Saved compressed full test outputs to {out_path}")
    
            # Compute daily metrics
            B, T, C, H, W = preds.shape
            for t in range(T):
                p = preds[:, t].contiguous()
                g = targets[:, t].contiguous()
                rmse = mean_squared_error(p, g).sqrt()
                mae = mean_absolute_error(p, g)
                mape = (torch.abs((p - g) / (g + 1e-5))).mean() * 100
                self.log(f"test_rmse_day{t+1}", rmse, on_epoch=True)
                self.log(f"test_mae_day{t+1}", mae, on_epoch=True)
                self.log(f"test_mape_day{t+1}", mape, on_epoch=True)
    
            # Save metrics to JSON
            with open(data_dir   / "test_metrics.json", "w") as f:
                json.dump(
                    {k: v.item() for k, v in self.trainer.callback_metrics.items() if isinstance(v, torch.Tensor)},
                    f
                )
                
            self.test_outputs = [] 
        except Exception as e:
            logger.warning(f"⚠️ Failed to compute or save stacked test outputs: {e}")



    def _safe_interpolate(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B, T, C, H_out, W_out = y_hat.shape
        H_tgt, W_tgt = y.shape[-2], y.shape[-1]
        if (H_out, W_out) == (H_tgt, W_tgt):
            return y_hat

        # collapse to 4D for bilinear interp
        if T == 1:
            y_hat_4d = y_hat.squeeze(1)
            y_hat_4d = F.interpolate(y_hat_4d, size=(H_tgt, W_tgt),
                                     mode="bilinear", align_corners=False)
            return y_hat_4d.unsqueeze(1)
        else:
            y_hat_4d = y_hat.reshape(B, T * C, H_out, W_out)
            y_hat_4d = F.interpolate(y_hat_4d, size=(H_tgt, W_tgt),
                                     mode="bilinear", align_corners=False)
            return y_hat_4d.reshape(B, T, C, H_tgt, W_tgt)
            
    def forward(self, x: torch.Tensor, **context: Dict[str, Any]) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor
            **context: Additional context parameters
            
        Returns:
            Model output tensor
        """
        try:
            if not x.is_cuda and self.model_device == "cuda":
                x = x.to(self.device)
            return self.model(
                x,
                residual=context.get("residual_learning", None),
                hour_day_context=context.get("hour_day_context", None),
                latlon_grid=context.get("latlon_grid", None),
            )
        except Exception as e:
            logger.error(f"Forward pass failed: {str(e)}")
            raise


    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]], batch_idx: int) -> torch.Tensor:
        """
        Training step for the model.
        
        Args:
            batch: Tuple of (input, target, context)
            batch_idx: Index of the current batch
            
        Returns:
            Loss tensor
        """
        if batch is None:
            self.log("skipped_batches", 1, prog_bar=True, on_step=True)
            return None
        try:
            x, y, context = batch
            if not x.is_cuda and self.model_device == "cuda":
                x = x.to(self.device)
                y = y.to(self.device)
                context = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in context.items()}
            
            y_hat = self.model(
                x,
                residual=context.get("residual_learning", None),
                hour_day_context=context.get("hour_day_context", None),
                latlon_grid=context.get("latlon_grid", None),
            )


            # print(f"[DEBUG] y shape: {y.shape}, y_hat shape: {y_hat.shape}")
            # Align output and target size
            y_hat = self._safe_interpolate(y_hat, y)

            
            # reconstruct full truth if you subtracted a climatology
            resid = context.get("residual_learning", None)
            if resid is not None:
                # Ensure batch dim
                if resid.dim() == 4:
                    resid = resid.unsqueeze(0)  # [T,C,H,W] → [1,T,C,H,W]
            
                # Now resid is [B_res, T_res, C_res, H_res, W_res]
                B_out, T_out, C_out, H_out, W_out = y_hat.shape
            
                # Time-align (use latest T frames)
                resid = resid[:, -T_out:, :, :, :]  # → [B_res, T_out, C_res, H_res, W_res]
            
                # Center crop if spatial resolution mismatches
                H_res, W_res = resid.shape[-2], resid.shape[-1]
                if (H_res, W_res) != (H_out, W_out):
                    dh, dw = H_res - H_out, W_res - W_out
                    top, left = dh // 2, dw // 2
                    resid = resid[..., top:top+H_out, left:left+W_out]
            
                # Broadcast to match y_hat
                resid = resid.expand_as(y_hat)
                y_full = y + resid
            else:
                y_full = y

    
            loss = self.criterion(y_hat, y_full)
            
            # Log training metrics
            # log **once per epoch** and show in the prog-bar
            self.log("train_loss", loss,     on_step=True, on_epoch=True, prog_bar=True)
            self.log("train_rmse", mean_squared_error(y_hat.reshape(-1), y_full.reshape(-1)).sqrt(),    on_step=True, on_epoch=True, prog_bar=True)
            self.log("train_mae",  mean_absolute_error(y_hat.reshape(-1), y_full.reshape(-1)), on_step=True, on_epoch=True, prog_bar=True)
            
            return loss
        except Exception as e:
            logger.error(f"Training step failed at batch {batch_idx}: {str(e)}")
            raise

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]], batch_idx: int) -> torch.Tensor:
        """
        Validation step for the model.
        
        Args:
            batch: Tuple of (input, target, context)
            batch_idx: Index of the current batch
            
        Returns:
            Loss tensor
        """
        try:
            x, y, context = batch
            if not x.is_cuda and self.model_device == "cuda":
                x = x.to(self.device)
                y = y.to(self.device)
                context = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in context.items()}
            
            y_hat = self.model(
                x,
                residual=context.get("residual_learning", None),
                hour_day_context=context.get("hour_day_context", None),
                latlon_grid=context.get("latlon_grid", None),
            )

            
            y_hat = self._safe_interpolate(y_hat, y)
            
            # reconstruct full truth
            resid = context.get("residual_learning", None)
            if resid is not None:
                # Ensure batch dim
                if resid.dim() == 4:
                    resid = resid.unsqueeze(0)  # [T,C,H,W] → [1,T,C,H,W]
            
                # Now resid is [B_res, T_res, C_res, H_res, W_res]
                B_out, T_out, C_out, H_out, W_out = y_hat.shape
            
                # Time-align (use latest T frames)
                resid = resid[:, -T_out:, :, :, :]  # → [B_res, T_out, C_res, H_res, W_res]
            
                # Center crop if spatial resolution mismatches
                H_res, W_res = resid.shape[-2], resid.shape[-1]
                if (H_res, W_res) != (H_out, W_out):
                    dh, dw = H_res - H_out, W_res - W_out
                    top, left = dh // 2, dw // 2
                    resid = resid[..., top:top+H_out, left:left+W_out]
            
                # Broadcast to match y_hat
                resid = resid.expand_as(y_hat)
                y_full = y + resid
            else:
                y_full = y

    
            loss = self.criterion(y_hat, y_full)
            rmse = mean_squared_error(y_hat.reshape(-1), y_full.reshape(-1)).sqrt()
            mae  = mean_absolute_error(  y_hat.reshape(-1), y_full.reshape(-1))
            # … log using y_full instead of y …


            
            # Store validation outputs
            # self.validation_outputs.append({
            #     'predictions': y_hat.cpu(),
            #     'targets': y.cpu(),
            #     'batch_idx': batch_idx
            # })
            # ===  Global Metrics (MAPE, nRMSE) ===
            y_true = y.reshape(-1)
            y_pred = y_hat.reshape(-1)


            
            rmse = mean_squared_error(y_hat.reshape(-1), y_full.reshape(-1)).sqrt()
            mae  = mean_absolute_error(  y_hat.reshape(-1), y_full.reshape(-1))

            
            mape = torch.mean(torch.abs((y_pred - y_true) / (y_true + 1e-6))) * 100  # %
            nrmse = rmse / (torch.mean(torch.abs(y_true)) + 1e-6)

            # Log validation metrics
            self.log("val_loss", loss, prog_bar=True, on_epoch=True)
            self.log("val_rmse", rmse, prog_bar=True, on_epoch=True)
            self.log("val_mae", mae, prog_bar=True, on_epoch=True)
            self.log("val_mape", mape, prog_bar=True, on_epoch=True)
            self.log("val_nrmse", nrmse, prog_bar=True, on_epoch=True)

            
            # Log per-variable metrics
            for i, var in enumerate(self.hparams["target_variables"]):
                self.log(f"val_{var}_rmse", mean_squared_error(y_hat[:, :, i], y_full[:, :, i]).sqrt(), on_epoch=True)
                self.log(f"val_{var}_mae", mean_absolute_error(y_hat[:, :, i], y_full[:, :, i]), on_epoch=True)


            # Log per-day metrics
            B, T, C, H, W = y_hat.shape
            

            for t in range(T):
                pred_t = y_hat[:, t].contiguous()
                target_t = y_full[:, t].contiguous()
            
                rmse_t = mean_squared_error(pred_t, target_t).sqrt()
                mae_t = mean_absolute_error(pred_t, target_t)
                mape_t = (torch.abs((pred_t - target_t) / (target_t + 1e-5))).mean() * 100
                nrmse_t = rmse_t / (torch.mean(torch.abs(target_t)) + 1e-6)   
            
                self.log(f"val_rmse_day{t+1}", rmse_t, prog_bar=False, on_epoch=True)
                self.log(f"val_mae_day{t+1}", mae_t, prog_bar=False, on_epoch=True)
                self.log(f"val_mape_day{t+1}", mape_t, prog_bar=False, on_epoch=True)
                self.log(f"val_nrmse_day{t+1}", nrmse_t, prog_bar=False, on_epoch=True)  

            return loss
        except Exception as e:
            logger.error(f"Validation step failed at batch {batch_idx}: {str(e)}")
            raise

    from datetime import datetime, timedelta

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]], batch_idx: int) -> torch.Tensor:
        try:
            x, y, context = batch
            # — Move to GPU if needed
            if not x.is_cuda and self.model_device == "cuda":
                x = x.to(self.device)
                y = y.to(self.device)
                context = {
                    k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                    for k, v in context.items()
                }
    
            # — Forward pass
            y_hat = self.model(
                x,
                residual=context.get("residual_learning", None),
                hour_day_context=context.get("hour_day_context", None),
                latlon_grid=context.get("latlon_grid", None),
            )
            self.last_test_outputs = y_hat
            resid = context.get("residual_learning", None)
            if resid is not None:
                # Ensure batch dim
                if resid.dim() == 4:
                    resid = resid.unsqueeze(0)  # [T,C,H,W] → [1,T,C,H,W]
            
                # Now resid is [B_res, T_res, C_res, H_res, W_res]
                B_out, T_out, C_out, H_out, W_out = y_hat.shape
            
                # Time-align (use latest T frames)
                resid = resid[:, -T_out:, :, :, :]  # → [B_res, T_out, C_res, H_res, W_res]
            
                # Center crop if spatial resolution mismatches
                H_res, W_res = resid.shape[-2], resid.shape[-1]
                if (H_res, W_res) != (H_out, W_out):
                    dh, dw = H_res - H_out, W_res - W_out
                    top, left = dh // 2, dw // 2
                    resid = resid[..., top:top+H_out, left:left+W_out]
            
                # Broadcast to match y_hat
                resid = resid.expand_as(y_hat)
                y_full = y + resid
            else:
                y_full = y


    
            # — Fix “flattened” output if model returned [T,1,C,H,W]
            B = x.size(0)
            if y_hat.ndim == 5 and y_hat.shape[1] == 1 and y_hat.shape[0] != B:
                # Permute from [T,1,C,H,W] → [1,T,C,H,W]
                y_hat = y_hat.permute(1, 0, 2, 3, 4)
                y     = y.permute(1, 0, 2, 3, 4)
    
            B, T, C, H, W = y_hat.shape

            # === Structured save for easy lookup ===
            # (creates logs/.../structured_test_outputs/)
            structured_root = Path(self.hparams["scratch_dir"]) / "structured_test_outputs" / self.hparams["run_id"]
            structured_root.mkdir(parents=True, exist_ok=True)

            save_structured_forecast(
                preds=y_hat.cpu(),
                timestamps=context.get("timestamps", []),
                forecast_resolution_hours=self.hparams["forecast_resolution_hours"],
                output_root=structured_root,
                batch_idx=batch_idx
            )

            # === Structured save of the ground truth ===
            save_structured_groundtruth(
                truths=y_full.cpu(),
                timestamps=context.get("timestamps", []),
                output_root=structured_root,
                batch_idx=batch_idx
            )



            # — Cache for stacking later
            self.test_outputs.append({
                "predictions": y_hat.cpu(),
                "targets":     y_full.cpu(),
                "timestamps":  context.get("timestamps", None),
                "batch_idx":   batch_idx
            })
    
            # — Per-step file export
            if self.test_outputs_dir is not None:
                y_hat_interp = self._safe_interpolate(y_hat, y)
                raw_ts = context.get("timestamps", [])
                timestamps = []
                
                # Normalize raw_ts to [B][T]
                if isinstance(raw_ts, list):
                    # 1) If strict_collate_skip_none gave you [T][B], transpose it:
                    if raw_ts and all(isinstance(row, list) for row in raw_ts) \
                           and len(raw_ts) == T and len(raw_ts[0]) == B:
                        # raw_ts is [T][B] → make it [B][T]:
                        timestamps = [list(row) for row in zip(*raw_ts)]
                    # 2) If it was already a flat [T] of strings
                    elif all(isinstance(t, str) for t in raw_ts):
                        timestamps = [raw_ts] * B
                    # 3) Or a flat [T] of datetimes
                    elif all(isinstance(t, datetime) for t in raw_ts):
                        fmt_ts = [t.strftime("%Y%m%d%H") for t in raw_ts]
                        timestamps = [fmt_ts] * B
                    # 4) Or already a [B][T] nested list
                    elif len(raw_ts) == B and all(isinstance(row, list) for row in raw_ts):
                        timestamps = [
                            [(t.strftime("%Y%m%d%H") if isinstance(t, datetime) else str(t))
                             for t in row]
                            for row in raw_ts
                        ]
                    # 5) Otherwise we give up
                    else:
                        timestamps = [["unknown"] * T for _ in range(B)]
                else:
                    timestamps = [["unknown"] * T for _ in range(B)]

    
                for i in range(B):
                    for t in range(T):
                        ts_str = timestamps[i][t]
                        if isinstance(ts_str, datetime):
                            ts_str = ts_str.strftime("%Y%m%d%H")
                        elif isinstance(ts_str, str):
                            try:
                                # Try parsing ISO format first
                                ts_str = datetime.fromisoformat(ts_str).strftime("%Y%m%d%H")
                            except ValueError:
                                try:
                                    # Fall back to your custom format
                                    dt_obj = datetime.strptime(ts_str, "%Y%m%d%H")
                                    ts_str = dt_obj.strftime("%Y%m%d%H")
                                except:
                                    ts_str = None

                        else:
                            ts_str = None
    
                        fname = (
                            f"{ts_str}_step{t+1}.pt"
                            if ts_str
                            else f"batch{batch_idx:03d}_sample{i:03d}_step{t+1}.pt"
                        )
                        torch.save({
                            "prediction":  y_hat_interp[i, t].cpu().half(),
                            "target":      y_full[i, t].cpu().half(),
                            "batch_idx":   batch_idx,
                            "sample_idx":  i,
                            "step":        t + 1,
                            "timestamp":   ts_str,
                        }, self.test_outputs_dir / fname)
    
            # — Finally, log your loss & metrics
            y_hat   = self._safe_interpolate(y_hat, y)
            loss    = self.criterion(y_hat, y_full)
            y_true  = y_full.reshape(-1)
            y_pred  = y_hat.reshape(-1)
    
            rmse    = mean_squared_error(y_pred, y_true).sqrt()
            mae     = mean_absolute_error(y_pred, y_true)
            mape    = (torch.abs((y_pred - y_true) / (y_true + 1e-6))).mean() * 100
            nrmse   = rmse / (torch.mean(torch.abs(y_true)) + 1e-6)
    
            tag = "test_loss_ema" if hasattr(self, "model_ema") and self.model_ema.device else "test_loss_raw"
            self.log(tag,        loss,    on_epoch=True)
            self.log(f"{tag}_rmse",  rmse,    on_epoch=True)
            self.log(f"{tag}_mae",   mae,     on_epoch=True)
            self.log(f"{tag}_mape",  mape,    on_epoch=True)
            self.log(f"{tag}_nrmse", nrmse,   on_epoch=True)
    
            # Per-variable & per-step metrics...
            for i, var in enumerate(self.hparams["target_variables"]):
                self.log(f"{tag}_{var}_rmse", mean_squared_error(y_hat[:,:,i], y_full[:,:,i]).sqrt(), on_epoch=True)
                self.log(f"{tag}_{var}_mae",  mean_absolute_error(y_hat[:,:,i], y_full[:,:,i]),     on_epoch=True)
            for t in range(T):
                pred_t   = y_hat[:, t].contiguous()
                target_t = y_full[:, t].contiguous()
                self.log(f"{tag}_rmse_day{t+1}", mean_squared_error(pred_t, target_t).sqrt(), on_epoch=True)
                self.log(f"{tag}_mae_day{t+1}",  mean_absolute_error(pred_t, target_t),     on_epoch=True)
                self.log(f"{tag}_mape_day{t+1}", (torch.abs((pred_t - target_t) / (target_t + 1e-5))).mean()*100, on_epoch=True)
    
            return loss
    
        except Exception as e:
            logger.error(f"Test step failed at batch {batch_idx}: {e}")
            raise


    
    def on_test_start(self) -> None:
        """Create a per-run directory for individual prediction files."""
        if self.logger is not None:
            run_id = self.hparams.get("run_id", datetime.now().strftime("%Y%m%d_%H%M%S"))
            base = Path(self.logger.log_dir)
            # e.g. logs/train_20250430_024629/test_outputs/predictions_train_20250430_024629
            self.test_outputs_dir = base / "test_outputs" / f"predictions_{run_id}"
            self.test_outputs_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Test outputs will be saved to: {self.test_outputs_dir}")



    def configure_optimizers(self):
        total_epochs  = self.hparams.get("max_epochs", 50)
        warmup_epochs = self.hparams.get("warmup_epochs", 5)
    
        # choose optimizer
        opt_name = self.hparams.get("optimizer_name", "AdamW")
        lr        = self.hparams["lr"]
        wd        = self.hparams.get("weight_decay", 0.01)
    
        if opt_name == "Lion":
            from lion_pytorch import Lion
            optimizer = Lion(self.parameters(), lr=lr, weight_decay=wd)
    
        elif opt_name == "AdamP":
            from adamp import AdamP
            optimizer = AdamP(self.parameters(), lr=lr, weight_decay=wd)
    
        else:  # "AdamW"
            optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd)
    
        # cosine schedule with warmup
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            cosine_epoch = epoch - warmup_epochs
            cosine_total = max(total_epochs - warmup_epochs, 1)
            return 0.5 * (1 + math.cos(math.pi * cosine_epoch / cosine_total))
    
        scheduler = {
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda),
            "interval":  "epoch",
            "monitor":   "val_loss",
        }
    
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
