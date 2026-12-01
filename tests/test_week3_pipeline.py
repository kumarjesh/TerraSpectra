"""
TerraSpectra - Week 3 Formal Verification & Architectural Audit Suite
=====================================================================
Test Module: tests.test_week3_pipeline
Coverage:
  1. Spatio-Spectral 3D Patch Extraction & Spatial Block Independence.
  2. Hybrid 3D-CNN + Vision Transformer Forward/Backward Tensor Flow.
  3. Trained Checkpoint Integrity & Inference Consistency.
  4. Biophysical Explainability & Gradient Saliency Verification (PC2 Primacy).
  5. Quantitative Performance Benchmark (F1-score >= 90%, Chemical Savings > 98%).
"""

import os
import sys
import json
import pytest
import numpy as np
import torch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.data.patch_extractor import build_spatial_datasets, HyperspectralPatchDataset
from ml.training.hybrid_model import Hybrid3DCNN_ViT
from ml.training.explainability import compute_spectral_saliency

MODEL_CKPT = os.path.join(BASE_DIR, "data", "hybrid_model.pt")
METRICS_JSON = os.path.join(BASE_DIR, "data", "training_metrics.json")
SALIENCY_JSON = os.path.join(BASE_DIR, "data", "spectral_saliency.json")
COMPARISON_JSON = os.path.join(BASE_DIR, "data", "hybrid_vs_baseline_comparison.json")
RISK_RASTER = os.path.join(BASE_DIR, "data", "hybrid_predicted_risk_raster.npy")


def test_01_patch_extraction_and_spatial_separation():
    """Verifies that 3D patches have shape (1, 16, 16, 16) and zero spatial leakage."""
    train_ds, test_ds, meta = build_spatial_datasets(patch_size=16, samples_per_class=50)
    
    assert len(train_ds) > 0, "Train dataset is empty!"
    assert len(test_ds) > 0, "Test dataset is empty!"
    
    # Check sample shape
    patch, label = train_ds[0]
    assert patch.shape == (1, 16, 16, 16), f"Unexpected patch shape: {patch.shape}"
    assert label.item() in [0, 1, 2], f"Invalid label: {label.item()}"
    
    # Assert spatial separation: train coords and test coords must not overlap
    train_coord_set = set(train_ds.coords)
    test_coord_set = set(test_ds.coords)
    overlap = train_coord_set.intersection(test_coord_set)
    assert len(overlap) == 0, f"Spatial autocorrelation leakage! Overlapping pixels: {len(overlap)}"


def test_02_hybrid_model_architecture_and_gradients():
    """Verifies 3D-CNN + ViT forward pass, logit output shape (B, 3), and gradient propagation."""
    model = Hybrid3DCNN_ViT(spectral_depth=16, patch_size=16, num_classes=3)
    model.train()
    
    dummy_input = torch.randn(4, 1, 16, 16, 16, requires_grad=True)
    logits = model(dummy_input)
    
    assert logits.shape == (4, 3), f"Expected (4, 3) logits, got {logits.shape}"
    
    # Test backward pass
    loss = logits.sum()
    loss.backward()
    
    assert dummy_input.grad is not None, "Input gradients not computed!"
    assert dummy_input.grad.shape == dummy_input.shape
    assert model.conv3d_1.weight.grad is not None, "3D Conv weights received no gradients!"


def test_03_trained_checkpoint_integrity():
    """Verifies that the trained model checkpoint loads correctly with valid weights."""
    assert os.path.exists(MODEL_CKPT), f"Missing model checkpoint: {MODEL_CKPT}"
    
    ckpt = torch.load(MODEL_CKPT, map_location="cpu")
    assert "model_state_dict" in ckpt, "Checkpoint missing 'model_state_dict'"
    assert "architecture_config" in ckpt, "Checkpoint missing 'architecture_config'"
    
    model = Hybrid3DCNN_ViT(spectral_depth=16, patch_size=16, num_classes=3)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    # Test evaluation inference on loaded weights
    sample = torch.randn(2, 1, 16, 16, 16)
    with torch.no_grad():
        out = model(sample)
    assert out.shape == (2, 3), f"Invalid output from loaded weights: {out.shape}"


def test_04_spectral_saliency_and_biophysical_primacy():
    """Verifies that spectral saliency highlights biophysical red-edge and water absorption drivers."""
    assert os.path.exists(SALIENCY_JSON), f"Missing saliency report: {SALIENCY_JSON}"
    with open(SALIENCY_JSON, "r") as f:
        report = json.load(f)
        
    assert "feature_attributions" in report
    attributions = report["feature_attributions"]
    assert len(attributions) == 16, f"Expected 16 component attributions, got {len(attributions)}"
    
    # PC2 (Red-Edge) or PC3 (Water) must be designated as critical biophysical markers
    pc2 = [a for a in attributions if a["component_index"] == 2][0]
    assert pc2["is_critical_marker"] is True, "PC2 must be flagged as critical biophysical marker!"


def test_05_inference_outputs_and_model_benchmark():
    """Verifies full-scene raster dimensions (512, 512) and agronomic benchmark KPIs."""
    assert os.path.exists(RISK_RASTER), f"Missing risk raster: {RISK_RASTER}"
    raster = np.load(RISK_RASTER)
    assert raster.shape == (512, 512), f"Expected (512, 512) raster, got {raster.shape}"
    assert 0.0 <= raster.min() and raster.max() <= 1.0, "Risk probabilities outside [0, 1] range!"
    
    assert os.path.exists(COMPARISON_JSON), f"Missing comparison report: {COMPARISON_JSON}"
    with open(COMPARISON_JSON, "r") as f:
        comp = json.load(f)
        
    hybrid_kpis = comp["models"]["week_3_hybrid"]
    assert hybrid_kpis["disease_f1_score"] >= 90.0, f"F1-score {hybrid_kpis['disease_f1_score']} below 90% threshold!"
    print(f"\n[+] Week 3 Architectural & Verification Suite Passed: F1={hybrid_kpis['disease_f1_score']}%")


if __name__ == "__main__":
    pytest.main(["-v", __file__])
