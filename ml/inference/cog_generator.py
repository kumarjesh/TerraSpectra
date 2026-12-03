"""
TerraSpectra - Cloud-Optimized GeoTIFF (COG) & Vectorization Engine
Module: ml.inference.cog_generator

Implements georeferenced Cloud-Optimized GeoTIFF (COG) generation with internal
pyramid overviews and vectorization of continuous risk rasters into 5-acre
management zones and GeoJSON precision spray polygon clusters.
"""

import os
import sys
import json
import time
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from PIL import Image, TiffImagePlugin

# Add project root to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Punjab 1,000-Acre AOI Geographic Bounds
PUNJAB_AOI_BOUNDS = {
    "min_lat": 30.7409,
    "max_lat": 30.7591,
    "min_lon": 76.1895,
    "max_lon": 76.2105,
    "center_lat": 30.7500,
    "center_lon": 76.2000,
    "total_acres": 1000.0,
    "epsg": 4326
}


def build_geotiff_tags(
    width: int,
    height: int,
    bounds: Dict[str, float] = PUNJAB_AOI_BOUNDS
) -> TiffImagePlugin.ImageFileDirectory_v2:
    """
    Constructs GeoTIFF header tags conforming to OGC GeoTIFF and COG specifications
    under EPSG:4326 (WGS84).
    """
    dx = (bounds["max_lon"] - bounds["min_lon"]) / float(width)
    dy = (bounds["max_lat"] - bounds["min_lat"]) / float(height)
    
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    
    # Software tag (305)
    tags[305] = "TerraSpectra Cloud-Optimized GeoTIFF Engine v1.2"
    
    # ModelPixelScaleTag (33550): (ScaleX, ScaleY, ScaleZ)
    tags[33550] = (float(dx), float(dy), 0.0)
    
    # ModelTiepointTag (33922): (I, J, K, X, Y, Z) - maps pixel (0,0) to top-left GPS (min_lon, max_lat)
    tags[33922] = (0.0, 0.0, 0.0, float(bounds["min_lon"]), float(bounds["max_lat"]), 0.0)
    
    # GeoKeyDirectoryTag (34735): EPSG 4326 WGS84 Geographic Coordinate System
    # KeyDirectoryVersion=1, KeyRevision=1, MinorRevision=0, NumberOfKeys=3
    # Key 1024 (GTModelTypeGeoKey) = 2 (ModelTypeGeographic)
    # Key 1025 (GTRasterTypeGeoKey) = 1 (RasterPixelIsArea)
    # Key 2048 (GeographicTypeGeoKey) = 4326 (GCS_WGS_84)
    tags[34735] = (
        1, 1, 0, 3,
        1024, 0, 1, 2,
        1025, 0, 1, 1,
        2048, 0, 1, 4326
    )
    
    return tags


def generate_cloud_optimized_geotiff(
    risk_raster: np.ndarray,
    output_tif_path: str,
    bounds: Dict[str, float] = PUNJAB_AOI_BOUNDS,
    overview_levels: Tuple[int, ...] = (2, 4, 8)
) -> Dict[str, Any]:
    """
    Generates a Cloud-Optimized GeoTIFF (COG) with pyramid overviews and LZW compression.
    
    Args:
        risk_raster: 2D numpy array with risk values in [0.0, 1.0].
        output_tif_path: Target path for the output .tif file.
        bounds: Georeference bounding box.
        overview_levels: Downsampling ratios for multi-resolution pyramid overviews.
        
    Returns:
        Metadata dict summarizing COG generation.
    """
    start_time = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(output_tif_path)), exist_ok=True)
    
    H, W = risk_raster.shape[:2]
    # Scale float [0.0, 1.0] to uint8 [0, 255]
    uint8_data = (np.clip(risk_raster, 0.0, 1.0) * 255.0).astype(np.uint8)
    base_img = Image.fromarray(uint8_data, mode="L")
    
    # Generate multi-resolution pyramid overviews (2x, 4x, 8x)
    overviews = []
    overview_meta = []
    for factor in overview_levels:
        ow = max(16, W // factor)
        oh = max(16, H // factor)
        ov_img = base_img.resize((ow, oh), Image.Resampling.BOX)
        overviews.append(ov_img)
        overview_meta.append({"level": f"{factor}x", "width": ow, "height": oh})
    
    # Build GeoTIFF metadata tags
    tags = build_geotiff_tags(W, H, bounds)
    
    # Save base image with LZW compression and append overview pyramids
    base_img.save(
        output_tif_path,
        format="TIFF",
        compression="tiff_lzw",
        tiffinfo=tags,
        save_all=True,
        append_images=overviews
    )
    
    file_size_kb = round(os.path.getsize(output_tif_path) / 1024.0, 2)
    elapsed_sec = round(time.time() - start_time, 3)
    
    metadata = {
        "output_path": output_tif_path,
        "format": "Cloud-Optimized GeoTIFF (COG)",
        "crs": "EPSG:4326 (WGS84)",
        "dimensions": {"width": W, "height": H},
        "overviews": overview_meta,
        "compression": "LZW",
        "file_size_kb": file_size_kb,
        "elapsed_seconds": elapsed_sec,
        "bounds": bounds
    }
    
    return metadata


def vectorize_management_zones(
    risk_raster: np.ndarray,
    bounds: Dict[str, float] = PUNJAB_AOI_BOUNDS,
    grid_rows: int = 14,
    grid_cols: int = 14,
    high_risk_threshold: float = 0.50,
    buffer_risk_threshold: float = 0.15
) -> Dict[str, Any]:
    """
    Vectorizes continuous risk raster into 5-acre management zones conforming to GeoJSON
    FeatureCollection format with precision variable-rate treatment attributes.
    
    Args:
        risk_raster: 2D numpy array of disease risk in [0.0, 1.0].
        bounds: Georeference bounding box.
        grid_rows: Number of grid rows (14x14 ~ 196 zones ~ 5.1 acres each for 1,000 acres).
        grid_cols: Number of grid cols.
        high_risk_threshold: Probability threshold for Critical tier (>0.50).
        buffer_risk_threshold: Probability threshold for Buffer tier (0.15 - 0.50).
        
    Returns:
        GeoJSON FeatureCollection dictionary.
    """
    H, W = risk_raster.shape[:2]
    min_lat, max_lat = bounds["min_lat"], bounds["max_lat"]
    min_lon, max_lon = bounds["min_lon"], bounds["max_lon"]
    
    dlat = (max_lat - min_lat) / grid_rows
    dlon = (max_lon - min_lon) / grid_cols
    
    cell_h = H // grid_rows
    cell_w = W // grid_cols
    zone_acreage = round(bounds["total_acres"] / (grid_rows * grid_cols), 2)
    
    features = []
    zone_counter = 1
    
    summary = {
        "total_zones": grid_rows * grid_cols,
        "healthy_zones": 0,
        "buffer_zones": 0,
        "critical_zones": 0,
        "total_acres": bounds["total_acres"],
        "critical_acres": 0.0,
        "buffer_acres": 0.0,
        "healthy_acres": 0.0
    }
    
    for r in range(grid_rows):
        for c in range(grid_cols):
            # Pixel bounds for this management zone
            r0 = r * cell_h
            r1 = min(H, (r + 1) * cell_h) if r < grid_rows - 1 else H
            c0 = c * cell_w
            c1 = min(W, (c + 1) * cell_w) if c < grid_cols - 1 else W
            
            cell_data = risk_raster[r0:r1, c0:c1]
            mean_risk = float(np.mean(cell_data)) if cell_data.size > 0 else 0.0
            max_risk = float(np.max(cell_data)) if cell_data.size > 0 else 0.0
            
            # GPS bounding box for this polygon (top-left, top-right, bottom-right, bottom-left)
            cell_top = max_lat - (r * dlat)
            cell_bot = max_lat - ((r + 1) * dlat)
            cell_left = min_lon + (c * dlon)
            cell_right = min_lon + ((c + 1) * dlon)
            
            center_lat = round((cell_top + cell_bot) / 2.0, 6)
            center_lon = round((cell_left + cell_right) / 2.0, 6)
            
            # Determine prescription tier
            if max_risk >= high_risk_threshold:
                tier = "Tier 3: Critical Hotspot"
                treatment = "Apply 3.5 L/acre Bio-Fungicide (Curative Systemic)"
                dosage = 3.5
                color = "#ef4444"
                summary["critical_zones"] += 1
                summary["critical_acres"] += zone_acreage
            elif max_risk >= buffer_risk_threshold:
                tier = "Tier 2: Protective Buffer"
                treatment = "Apply 1.2 L/acre Copper Octanoate (Preventative Bio-Protectant)"
                dosage = 1.2
                color = "#f59e0b"
                summary["buffer_zones"] += 1
                summary["buffer_acres"] += zone_acreage
            else:
                tier = "Tier 1: Healthy Foliage"
                treatment = "No Spray Needed (Zero Chemical Application)"
                dosage = 0.0
                color = "#10b981"
                summary["healthy_zones"] += 1
                summary["healthy_acres"] += zone_acreage
            
            polygon_coords = [
                [round(cell_left, 6), round(cell_top, 6)],
                [round(cell_right, 6), round(cell_top, 6)],
                [round(cell_right, 6), round(cell_bot, 6)],
                [round(cell_left, 6), round(cell_bot, 6)],
                [round(cell_left, 6), round(cell_top, 6)]
            ]
            
            zone_id = f"ZONE_{zone_counter:03d}"
            zone_counter += 1
            
            feature = {
                "type": "Feature",
                "id": zone_id,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [polygon_coords]
                },
                "properties": {
                    "zone_id": zone_id,
                    "grid_coord": f"R{r+1:02d}C{c+1:02d}",
                    "area_acres": zone_acreage,
                    "center_gps": {"lat": center_lat, "lon": center_lon},
                    "mean_risk_score": round(mean_risk, 4),
                    "max_risk_score": round(max_risk, 4),
                    "tier": tier,
                    "color": color,
                    "recommended_action": treatment,
                    "chemical_dosage_l_per_acre": dosage
                }
            }
            features.append(feature)
            
    summary["critical_acres"] = round(summary["critical_acres"], 2)
    summary["buffer_acres"] = round(summary["buffer_acres"], 2)
    summary["healthy_acres"] = round(summary["healthy_acres"], 2)
    
    geojson_collection = {
        "type": "FeatureCollection",
        "name": "TerraSpectra_Punjab_5Acre_Management_Zones",
        "crs": {
            "type": "name",
            "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}
        },
        "metadata": {
            "farm_name": "Punjab 1,000-Acre Agricultural Monitoring AOI",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "summary": summary
        },
        "features": features
    }
    
    return geojson_collection


if __name__ == "__main__":
    print("Testing COG Generator & Vectorizer...")
    
    # 1. Create realistic 512x512 disease risk map with a hotspot cluster
    risk_test = np.full((512, 512), 0.05, dtype=np.float32)
    # Add localized infection hotspot at center (approx ~4.4 acres)
    yy, xx = np.ogrid[:512, :512]
    dist = np.sqrt((yy - 256)**2 + (xx - 256)**2)
    hotspot_mask = dist < 45
    risk_test[hotspot_mask] = np.clip(0.95 - (dist[hotspot_mask] / 45.0) * 0.4, 0.0, 1.0)
    
    # Buffer ring around hotspot
    buffer_mask = (dist >= 45) & (dist < 80)
    risk_test[buffer_mask] = np.clip(0.45 - ((dist[buffer_mask] - 45) / 35.0) * 0.35, 0.0, 1.0)
    
    # 2. Test COG Generation
    out_cog_path = os.path.join(BASE_DIR, "data", "punjab_farm_risk_cog.tif")
    cog_meta = generate_cloud_optimized_geotiff(risk_test, out_cog_path)
    print("COG Metadata:", json.dumps(cog_meta, indent=2))
    assert os.path.exists(out_cog_path), "COG file was not created!"
    
    # 3. Test Vectorization into 5-acre management zones
    out_geojson_path = os.path.join(BASE_DIR, "data", "management_zones_week4.geojson")
    geojson_data = vectorize_management_zones(risk_test)
    with open(out_geojson_path, "w") as f:
        json.dump(geojson_data, f, indent=2)
        
    print(f"Generated {len(geojson_data['features'])} management zones.")
    print("Zone Summary:", json.dumps(geojson_data["metadata"]["summary"], indent=2))
    assert len(geojson_data["features"]) == 196, "Expected 196 5-acre zones!"
    print("PASS: COG generation and vectorization validated successfully.")
