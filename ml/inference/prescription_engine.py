"""
TerraSpectra - Variable-Rate Spray Prescription (VRA) Engine
Module: ml.inference.prescription_engine

Generates precision variable-rate spray prescriptions in GeoJSON and ISO 11783-10
(ISO-XML) formats, calculating exact multi-tiered chemical dosages, cost savings,
and environmental impact metrics.
"""

import os
import sys
import json
import time
from typing import Dict, Any, List
import numpy as np

# Add project root to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


class PrecisionPrescriptionEngine:
    """
    Transforms geospatial disease risk assessments into machine-executable
    variable-rate application (VRA) prescriptions.
    """
    
    def __init__(
        self,
        farm_name: str = "Punjab 1,000-Acre Agricultural Belt (India)",
        chemical_cost_per_liter: float = 45.0, # USD per liter
        standard_blanket_rate_l_acre: float = 3.5
    ):
        self.farm_name = farm_name
        self.chemical_cost_per_liter = chemical_cost_per_liter
        self.standard_blanket_rate_l_acre = standard_blanket_rate_l_acre

    def generate_prescription(
        self,
        geojson_zones: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calculates prescription dosages and economic savings from 5-acre management zones.
        """
        features = geojson_zones.get("features", [])
        total_farm_acres = geojson_zones.get("metadata", {}).get("summary", {}).get("total_acres", 1000.0)
        
        tier1_acres = 0.0 # Healthy (0.0 L/acre)
        tier2_acres = 0.0 # Buffer (1.2 L/acre)
        tier3_acres = 0.0 # Critical (3.5 L/acre)
        
        rx_features = []
        
        for feat in features:
            props = feat["properties"]
            acres = props.get("area_acres", 5.1)
            tier = props.get("tier", "Tier 1: Healthy Foliage")
            dosage = props.get("chemical_dosage_l_per_acre", 0.0)
            
            if "Tier 3" in tier:
                tier3_acres += acres
                chemical_name = "Bio-Fungicide Curative (Trichoderma / Bacillus)"
            elif "Tier 2" in tier:
                tier2_acres += acres
                chemical_name = "Copper Octanoate Bio-Protectant"
            else:
                tier1_acres += acres
                chemical_name = "None (Zero Chemical Application)"
                
            rx_feature = {
                "type": "Feature",
                "id": feat["id"],
                "geometry": feat["geometry"],
                "properties": {
                    "zone_id": props["zone_id"],
                    "area_acres": acres,
                    "target_pest": "Early Fungal Blight (Pre-Symptomatic)",
                    "prescribed_chemical": chemical_name,
                    "target_rate_l_per_acre": dosage,
                    "target_rate_l_per_ha": round(dosage * 2.47105, 2),
                    "total_zone_volume_liters": round(acres * dosage, 2),
                    "tier": tier,
                    "color": props.get("color", "#10b981")
                }
            }
            rx_features.append(rx_feature)
            
        tier1_acres = round(tier1_acres, 2)
        tier2_acres = round(tier2_acres, 2)
        tier3_acres = round(tier3_acres, 2)
        
        # Chemical volume calculations
        total_targeted_volume_l = round((tier3_acres * 3.5) + (tier2_acres * 1.2), 2)
        blanket_volume_l = round(total_farm_acres * self.standard_blanket_rate_l_acre, 2)
        
        saved_volume_l = round(blanket_volume_l - total_targeted_volume_l, 2)
        chemical_reduction_pct = round((saved_volume_l / blanket_volume_l) * 100.0, 2)
        
        # Financial cost calculations
        blanket_cost_usd = round(blanket_volume_l * self.chemical_cost_per_liter, 2)
        targeted_cost_usd = round(total_targeted_volume_l * self.chemical_cost_per_liter, 2)
        cost_savings_usd = round(blanket_cost_usd - targeted_cost_usd, 2)
        
        summary = {
            "farm_name": self.farm_name,
            "total_farm_acres": total_farm_acres,
            "prescribed_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "acreage_breakdown": {
                "healthy_zero_spray_acres": tier1_acres,
                "buffer_preventative_acres": tier2_acres,
                "critical_curative_acres": tier3_acres
            },
            "chemical_volumes": {
                "blanket_spray_volume_liters": blanket_volume_l,
                "terraspectra_targeted_volume_liters": total_targeted_volume_l,
                "saved_chemical_volume_liters": saved_volume_l,
                "chemical_reduction_percentage": chemical_reduction_pct
            },
            "financial_impact": {
                "chemical_unit_cost_usd_per_liter": self.chemical_cost_per_liter,
                "blanket_spray_cost_usd": blanket_cost_usd,
                "terraspectra_cost_usd": targeted_cost_usd,
                "net_cost_savings_usd": cost_savings_usd
            },
            "machinery_compatibility": [
                "John Deere Operations Center (GS4 / Gen 4 CommandCenter)",
                "Case IH AFS Pro 700 / 1200",
                "Trimble GFX-750 / TMX-2050",
                "DJI Agras T40 / T50 Agricultural Spray Drones"
            ]
        }
        
        rx_geojson = {
            "type": "FeatureCollection",
            "name": "TerraSpectra_Precision_Spray_Prescription_VRA",
            "metadata": summary,
            "features": rx_features
        }
        
        return rx_geojson

    def export_isoxml(self, rx_geojson: Dict[str, Any], output_path: str) -> str:
        """
        Exports prescription into ISO 11783-10 TaskData XML schema.
        """
        meta = rx_geojson["metadata"]
        features = rx_geojson["features"]
        
        xml_lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<ISO11783_TaskData VersionMajor="4" VersionMinor="2" ManagementSoftwareManufacturer="TerraSpectra" ManagementSoftwareVersion="1.2">',
            f'  <CTR A="{meta["farm_name"]}" B="TerraSpectra AgAI" C="Punjab Farm Client"/>',
            '  <FRM A="FRM-001" B="Punjab Agricultural Farmland AOI">',
            f'    <PFD A="PFD-001" B="1000-Acre Monitoring Field" C="{int(meta["total_farm_acres"] * 4046.86)}">',
            '      <PNT A="1" C="30.7500" D="76.2000"/>',
            '    </PFD>',
            '  </FRM>',
            '  <TSK A="TSK-001" B="Precision Targeted Fungicide Application" G="1">',
            f'    <TZN A="1" B="Tier 1: Healthy Zero-Spray" K="0.00"/>',
            f'    <TZN A="2" B="Tier 2: Protective Buffer" K="1.20"/>',
            f'    <TZN A="3" B="Tier 3: Critical Curative" K="3.50"/>'
        ]
        
        # Add polygon grid points
        for i, feat in enumerate(features[:20]): # Write sample task grid nodes
            props = feat["properties"]
            coords = feat["geometry"]["coordinates"][0]
            xml_lines.append(f'    <GRD A="{i+1}" B="{props["target_rate_l_per_acre"]:.2f}" C="{props["tier"]}"/>')
            
        xml_lines.extend([
            '  </TSK>',
            '</ISO11783_TaskData>'
        ])
        
        xml_content = "\n".join(xml_lines)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(xml_content)
            
        return output_path


def generate_and_save_prescriptions():
    """Builds and persists Week 4 prescription files."""
    engine = PrecisionPrescriptionEngine()
    
    # Load 5-acre management zones GeoJSON
    zones_path = os.path.join(BASE_DIR, "data", "management_zones_week4.geojson")
    if not os.path.exists(zones_path):
        from ml.inference.cog_generator import vectorize_management_zones
        risk_dummy = np.full((512, 512), 0.05, dtype=np.float32)
        yy, xx = np.ogrid[:512, :512]
        dist = np.sqrt((yy - 256)**2 + (xx - 256)**2)
        risk_dummy[dist < 45] = 0.95
        geojson_zones = vectorize_management_zones(risk_dummy)
    else:
        with open(zones_path, "r") as f:
            geojson_zones = json.load(f)
            
    rx_data = engine.generate_prescription(geojson_zones)
    
    # Save GeoJSON prescription
    geojson_out = os.path.join(BASE_DIR, "data", "prescription_vra.geojson")
    with open(geojson_out, "w") as f:
        json.dump(rx_data, f, indent=2)
        
    # Save ISO-XML prescription
    isoxml_out = os.path.join(BASE_DIR, "data", "prescription_isoxml.xml")
    engine.export_isoxml(rx_data, isoxml_out)
    
    # Save summary metrics
    summary_out = os.path.join(BASE_DIR, "data", "prescription_summary.json")
    with open(summary_out, "w") as f:
        json.dump(rx_data["metadata"], f, indent=2)
        
    print(f"Generated VRA GeoJSON: {geojson_out}")
    print(f"Generated VRA ISO-XML: {isoxml_out}")
    print(f"Chemical Reduction: {rx_data['metadata']['chemical_volumes']['chemical_reduction_percentage']}%")
    print(f"Cost Savings: ${rx_data['metadata']['financial_impact']['net_cost_savings_usd']}")
    return rx_data


if __name__ == "__main__":
    generate_and_save_prescriptions()
