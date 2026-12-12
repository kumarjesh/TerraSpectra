"""
TerraSpectra - Week 4 Automated Verification & Acceptance Gate 4 Test Suite
File: tests/test_week4_pipeline.py

Comprehensive tests verifying:
1. Chunked tiling inference with 2D cosine halo blending (zero seam artifacts).
2. Cloud-Optimized GeoTIFF (COG) generation with multi-resolution pyramids and WGS84 CRS.
3. 5-acre management zone vectorization into OGC-compliant GeoJSON.
4. 4-week biological temporal disease progression and spectral red-edge blue shifts.
5. Multi-tiered variable-rate spray prescription (VRA), chemical reduction, and ISO-XML.
6. FastAPI production endpoints for temporal navigation, prescription downloads, and COG.
"""

import os
import sys
import json
import pytest
import numpy as np
from PIL import Image

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.inference.tiling_engine import TiledInferenceEngine, generate_cosine_weight_window
from ml.inference.cog_generator import (
    generate_cloud_optimized_geotiff,
    vectorize_management_zones,
    PUNJAB_AOI_BOUNDS
)
from ml.inference.temporal_engine import (
    TemporalProgressionEngine,
    STAGE_DEFINITIONS,
    generate_synthetic_220_curve
)
from ml.inference.prescription_engine import PrecisionPrescriptionEngine


def test_tiling_engine_cosine_blending():
    """Verifies that sliding window tiling produces seamless spatial output with peak RAM < 150MB."""
    engine = TiledInferenceEngine(tile_size=256, halo_margin=16, batch_size=4)
    
    # 512x512 smooth spatial field
    yy, xx = np.meshgrid(np.linspace(0, 1, 512), np.linspace(0, 1, 512), indexing='ij')
    sim_field = (np.sin(yy * 3.14) * np.cos(xx * 3.14)).astype(np.float32)
    input_raster = np.repeat(sim_field[:, :, np.newaxis], 16, axis=2)
    
    def predict_mock(batch):
        return np.mean(batch, axis=-1)
        
    seamless_map, meta = engine.predict_raster_seamless(input_raster, predict_mock)
    
    assert seamless_map.shape == (512, 512), "Tiled output dimension mismatch"
    assert meta["total_tiles"] == 9, "Expected 9 overlapping 256x256 tiles for 512x512 raster"
    assert meta["elapsed_seconds"] < 45.0, "Full scene inference must complete in <45s"
    assert meta["peak_ram_mb"] < 150.0, "Peak RAM must remain below 150MB"
    assert meta["seam_discontinuity_delta"] < 0.010, "Seam continuity failed threshold"


def test_cog_generation_and_overviews(tmp_path):
    """Verifies Cloud-Optimized GeoTIFF generation, compression, and pyramid overviews."""
    test_risk = np.full((256, 256), 0.25, dtype=np.float32)
    test_tif = str(tmp_path / "test_cog.tif")
    
    meta = generate_cloud_optimized_geotiff(test_risk, test_tif)
    
    assert os.path.exists(test_tif), "COG file was not written"
    assert meta["format"] == "Cloud-Optimized GeoTIFF (COG)"
    assert meta["compression"] == "LZW"
    assert len(meta["overviews"]) == 3, "Expected 3 pyramid overview levels (2x, 4x, 8x)"
    
    # Verify image can be opened and contains multiple pages
    with Image.open(test_tif) as img:
        assert img.size == (256, 256)
        assert getattr(img, "n_frames", 1) == 4 # 1 base + 3 overviews


def test_management_zones_vectorization():
    """Verifies that 1,000-acre farm raster is partitioned into 196 5-acre management zones."""
    risk_raster = np.zeros((512, 512), dtype=np.float32)
    # Mark a 5-acre cluster as critical infection
    risk_raster[240:272, 240:272] = 0.92
    
    geojson_zones = vectorize_management_zones(risk_raster)
    
    assert geojson_zones["type"] == "FeatureCollection"
    assert len(geojson_zones["features"]) == 196, "Expected 14x14 = 196 management zones"
    
    # Check first zone properties
    f0 = geojson_zones["features"][0]
    assert "zone_id" in f0["properties"]
    assert "area_acres" in f0["properties"]
    assert "tier" in f0["properties"]
    assert "chemical_dosage_l_per_acre" in f0["properties"]
    assert f0["geometry"]["type"] == "Polygon"


def test_temporal_progression_stages():
    """Verifies the 4-week biological temporal simulation and spectral red-edge shifts."""
    engine = TemporalProgressionEngine(raster_size=256)
    stages = engine.generate_all_stages()
    
    assert len(stages) == 4, "Expected exactly 4 temporal stages (Day -21, -14, -7, 0)"
    
    # Verify Day -21 has 3-week lead time and 20nm blue shift
    t_21 = stages["T_minus_21"]
    assert t_21["lead_time_weeks"] == 3
    assert t_21["red_edge_inflection_nm"] == 706.0
    assert t_21["chemical_savings_pct"] >= 99.0
    
    # Verify Day 0 has 0-week lead time
    t_0 = stages["T_0"]
    assert t_0["lead_time_weeks"] == 0
    assert t_0["metrics"]["critical_acres"] > t_21["metrics"]["critical_acres"]
    
    # Check 220-band curve generation
    curve_21 = generate_synthetic_220_curve("T_minus_21")
    assert len(curve_21) == 220, "Expected 220 spectral channels"
    assert 400.0 <= curve_21[0]["wavelength_nm"] <= 2500.0


def test_prescription_savings_and_isoxml(tmp_path):
    """Verifies variable-rate chemical savings calculations and ISO-XML schema compliance."""
    engine = PrecisionPrescriptionEngine(farm_name="Test Farm", chemical_cost_per_liter=45.0)
    
    # Dummy zones: 1 critical (5 ac), 2 buffer (10 ac), rest healthy (985 ac)
    dummy_zones = {
        "metadata": {"summary": {"total_acres": 1000.0}},
        "features": [
            {
                "type": "Feature",
                "id": "Z1",
                "geometry": {"type": "Polygon", "coordinates": [[[76.2, 30.7], [76.21, 30.7], [76.21, 30.71], [76.2, 30.7]]]},
                "properties": {"zone_id": "Z1", "area_acres": 5.0, "tier": "Tier 3: Critical Hotspot", "chemical_dosage_l_per_acre": 3.5}
            },
            {
                "type": "Feature",
                "id": "Z2",
                "geometry": {"type": "Polygon", "coordinates": [[[76.2, 30.7], [76.21, 30.7], [76.21, 30.71], [76.2, 30.7]]]},
                "properties": {"zone_id": "Z2", "area_acres": 10.0, "tier": "Tier 2: Protective Buffer", "chemical_dosage_l_per_acre": 1.2}
            },
            {
                "type": "Feature",
                "id": "Z3",
                "geometry": {"type": "Polygon", "coordinates": [[[76.2, 30.7], [76.21, 30.7], [76.21, 30.71], [76.2, 30.7]]]},
                "properties": {"zone_id": "Z3", "area_acres": 985.0, "tier": "Tier 1: Healthy Foliage", "chemical_dosage_l_per_acre": 0.0}
            }
        ]
    }
    
    rx_result = engine.generate_prescription(dummy_zones)
    vols = rx_result["metadata"]["chemical_volumes"]
    fin = rx_result["metadata"]["financial_impact"]
    
    # Blanket spray = 1000 * 3.5 = 3500 L
    # Targeted = (5 * 3.5) + (10 * 1.2) = 17.5 + 12 = 29.5 L
    # Savings = 3500 - 29.5 = 3470.5 L (~99.16%)
    assert vols["blanket_spray_volume_liters"] == 3500.0
    assert vols["terraspectra_targeted_volume_liters"] == 29.5
    assert vols["chemical_reduction_percentage"] > 99.0
    assert fin["net_cost_savings_usd"] > 150000.0
    
    # Verify ISO-XML export
    xml_out = str(tmp_path / "test_isoxml.xml")
    engine.export_isoxml(rx_result, xml_out)
    assert os.path.exists(xml_out)
    with open(xml_out, "r") as f:
        xml_text = f.read()
    assert "<ISO11783_TaskData" in xml_text
    assert "ManagementSoftwareManufacturer=\"TerraSpectra\"" in xml_text


def test_fastapi_week4_endpoints():
    """Verifies that all Week 4 FastAPI endpoints return HTTP 200 and valid schemas."""
    from fastapi.testclient import TestClient
    from backend.app.main import app
    
    client = TestClient(app)
    
    # 1. Temporal stages
    res = client.get("/api/v1/temporal/stages")
    assert res.status_code == 200
    stages = res.json()
    assert "T_minus_21" in stages
    assert "T_0" in stages
    
    # 2. Temporal risk map
    res = client.get("/api/v1/temporal/risk-map?stage=T_minus_21")
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    
    # 3. Temporal spectral curve
    res = client.get("/api/v1/temporal/spectral-curve?stage=T_minus_21")
    assert res.status_code == 200
    curve_data = res.json()
    assert len(curve_data["bands_220"]) == 220
    
    # 4. Prescription GeoJSON export
    res = client.get("/api/v1/prescription/export?format=geojson")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/geo+json"
    geojson = res.json()
    assert geojson["type"] == "FeatureCollection"
    
    # 5. COG Metadata
    res = client.get("/api/v1/cog/metadata")
    assert res.status_code == 200
    cog_meta = res.json()
    assert cog_meta["format"] == "Cloud-Optimized GeoTIFF (COG)"
    assert cog_meta["crs"] == "EPSG:4326 (WGS84)"
