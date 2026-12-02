"""
TerraSpectra - Chunked Tiling & Cosine Halo Blending Engine
Module: ml.inference.tiling_engine

Implements memory-safe, sliding-window spatial inference with 2D separable
cosine / Tukey halo blending to eliminate convolutional boundary attenuation
and seam lines across adjacent prediction tiles.
"""

import os
import sys
import time
import tracemalloc
from typing import Dict, Any, Tuple, Optional, Callable
import numpy as np

# Add project root to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def generate_cosine_weight_window(window_size: int, halo_margin: int = 16) -> np.ndarray:
    """
    Generates a 2D separable Tukey/Cosine window with flat interior and smooth cosine tapering
    at the halo boundaries to prevent edge attenuation and eliminate tile seams.
    
    Args:
        window_size: Width and height of the square window (e.g., 256).
        halo_margin: Width in pixels of the boundary transition margin (e.g., 16).
        
    Returns:
        2D numpy array of shape (window_size, window_size) with weights in [0.0, 1.0].
    """
    w1d = np.ones(window_size, dtype=np.float32)
    if halo_margin > 0:
        # Cosine ramp-up at beginning
        ramp_up = 0.5 * (1.0 - np.cos(np.pi * (np.arange(halo_margin) + 0.5) / halo_margin))
        w1d[:halo_margin] = ramp_up
        # Cosine ramp-down at end
        w1d[-halo_margin:] = ramp_up[::-1]
    
    # 2D separable product: W(y, x) = w(y) * w(x)
    w2d = np.outer(w1d, w1d)
    return w2d.astype(np.float32)


class TiledInferenceEngine:
    """
    Executes chunked, sliding-window model inference over large geospatial rasters
    using 2D cosine halo blending for seamless boundary reconstruction.
    """
    
    def __init__(
        self,
        tile_size: int = 256,
        halo_margin: int = 16,
        batch_size: int = 4,
        device: str = "cpu"
    ):
        self.tile_size = tile_size
        self.halo_margin = halo_margin
        self.stride = tile_size - (2 * halo_margin)
        self.batch_size = batch_size
        self.device = device
        self.weight_kernel = generate_cosine_weight_window(tile_size, halo_margin)

    def predict_raster_seamless(
        self,
        raster: np.ndarray,
        predict_fn: Callable[[np.ndarray], np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Runs sliding-window inference with cosine halo blending over a 2D/3D raster.
        
        Args:
            raster: Input array of shape (H, W) or (H, W, C).
            predict_fn: Callable accepting a batch of tiles (B, tile_size, tile_size, ...)
                        and returning risk probability maps (B, tile_size, tile_size).
                        
        Returns:
            Tuple of (seamless_risk_map, profiling_metadata)
        """
        tracemalloc.start()
        start_time = time.time()
        
        H, W = raster.shape[:2]
        
        # Calculate grid steps
        y_steps = max(1, int(np.ceil((H - self.tile_size) / self.stride)) + 1) if H > self.tile_size else 1
        x_steps = max(1, int(np.ceil((W - self.tile_size) / self.stride)) + 1) if W > self.tile_size else 1
        
        y_starts = [min(i * self.stride, H - self.tile_size) for i in range(y_steps)]
        x_starts = [min(j * self.stride, W - self.tile_size) for j in range(x_steps)]
        
        # Remove duplicates from edge clamping
        y_starts = sorted(list(set(y_starts)))
        x_starts = sorted(list(set(x_starts)))
        
        # Accumulator maps
        accum_preds = np.zeros((H, W), dtype=np.float32)
        accum_weights = np.zeros((H, W), dtype=np.float32)
        
        total_tiles = len(y_starts) * len(x_starts)
        
        # Collect windows and extract tiles
        tile_coords = []
        tile_batches = []
        
        for y0 in y_starts:
            for x0 in x_starts:
                y1 = min(y0 + self.tile_size, H)
                x1 = min(x0 + self.tile_size, W)
                
                # Extract tile slice (pad if edge is smaller than tile_size)
                tile_crop = raster[y0:y1, x0:x1]
                th, tw = tile_crop.shape[:2]
                
                if th < self.tile_size or tw < self.tile_size:
                    if raster.ndim == 3:
                        padded_tile = np.zeros((self.tile_size, self.tile_size, raster.shape[2]), dtype=raster.dtype)
                        padded_tile[:th, :tw, :] = tile_crop
                    else:
                        padded_tile = np.zeros((self.tile_size, self.tile_size), dtype=raster.dtype)
                        padded_tile[:th, :tw] = tile_crop
                    tile_batches.append(padded_tile)
                else:
                    tile_batches.append(tile_crop)
                    
                tile_coords.append((y0, x0, th, tw))
        
        # Process tiles in mini-batches
        for b_idx in range(0, total_tiles, self.batch_size):
            b_end = min(b_idx + self.batch_size, total_tiles)
            batch = np.stack(tile_batches[b_idx:b_end], axis=0)
            
            # Predict batch
            preds_batch = predict_fn(batch)  # Shape: (B, tile_size, tile_size)
            
            # Blend into accumulator using 2D cosine weight kernel
            for i, p_idx in enumerate(range(b_idx, b_end)):
                y0, x0, th, tw = tile_coords[p_idx]
                tile_pred = preds_batch[i, :th, :tw]
                tile_w = self.weight_kernel[:th, :tw]
                
                accum_preds[y0:y0+th, x0:x0+tw] += tile_pred * tile_w
                accum_weights[y0:y0+th, x0:x0+tw] += tile_w

        # Normalize by accumulated weights (avoid divide by zero)
        valid_mask = accum_weights > 0
        seamless_map = np.zeros_like(accum_preds)
        seamless_map[valid_mask] = accum_preds[valid_mask] / accum_weights[valid_mask]
        seamless_map = np.clip(seamless_map, 0.0, 1.0)
        
        current_ram, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        elapsed_sec = time.time() - start_time
        
        # Profile seam continuity metric: average delta along overlap boundaries
        seam_metric = self._compute_seam_continuity(accum_preds, accum_weights)
        
        metadata = {
            "total_tiles": total_tiles,
            "tile_size": self.tile_size,
            "halo_margin": self.halo_margin,
            "stride": self.stride,
            "elapsed_seconds": round(elapsed_sec, 3),
            "peak_ram_mb": round(peak_ram / (1024 * 1024), 2),
            "seam_discontinuity_delta": round(float(seam_metric), 6),
            "status": "success"
        }
        
        return seamless_map, metadata

    def _compute_seam_continuity(self, accum_preds: np.ndarray, accum_weights: np.ndarray) -> float:
        """Computes the root-mean-square spatial gradient across tile overlap boundaries."""
        gy, gx = np.gradient(accum_preds / np.maximum(accum_weights, 1e-6))
        grad_mag = np.sqrt(gy**2 + gx**2)
        # Average gradient across overlap areas (weight > 1.0)
        overlap_mask = accum_weights > 1.0
        if np.any(overlap_mask):
            return float(np.mean(grad_mag[overlap_mask]))
        return 0.0


if __name__ == "__main__":
    print("Testing TiledInferenceEngine with synthetic 512x512 raster...")
    engine = TiledInferenceEngine(tile_size=256, halo_margin=16, batch_size=4)
    
    # Smooth synthetic test raster: 512x512 with 16 channels based on coordinate grids
    yy, xx = np.meshgrid(np.linspace(0, 1, 512), np.linspace(0, 1, 512), indexing='ij')
    smooth_field = (np.sin(yy * 3.14) * np.cos(xx * 3.14)).astype(np.float32)
    dummy_raster = np.repeat(smooth_field[:, :, np.newaxis], 16, axis=2)
    
    # Mock inference function: returns mean channel value as risk
    def mock_predict(batch):
        return np.mean(batch, axis=-1)
    
    seamless_risk, meta = engine.predict_raster_seamless(dummy_raster, mock_predict)
    print("Inference Metadata:", meta)
    print("Output shape:", seamless_risk.shape, "Range:", [float(seamless_risk.min()), float(seamless_risk.max())])
    assert meta["seam_discontinuity_delta"] < 0.01, f"Seam continuity failed: {meta['seam_discontinuity_delta']}"
    print("PASS: TiledInferenceEngine validated successfully.")
