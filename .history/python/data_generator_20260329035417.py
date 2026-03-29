"""
AquaWatch Tunisia - Générateur de Données Synthétiques
=======================================================
Simule les indices spectraux et SAR pour 200+ puits en Tunisie
basé sur les signatures réelles de Sentinel-1 et Sentinel-2.

Indices utilisés:
- NDVI  : Normalized Difference Vegetation Index (végétation anormale autour d'un puits)
- NDWI  : Normalized Difference Water Index (humidité du sol élevée)
- NDMI  : Normalized Difference Moisture Index
- SAR   : Synthetic Aperture Radar backscatter (Sentinel-1) - humidité sol
- BSI   : Bare Soil Index
"""

import numpy as np
import pandas as pd
import json
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# =========================================================
# Bounding boxes des gouvernorats de Tunisie (lat, lon)
# =========================================================
GOUVERNORATS = {
    "Sfax":         {"lat_range": (34.5, 35.2),  "lon_range": (10.0, 10.9), "risk_base": 0.85},
    "Gabès":        {"lat_range": (33.5, 34.2),  "lon_range": (9.5,  10.3), "risk_base": 0.80},
    "Médenine":     {"lat_range": (32.8, 33.6),  "lon_range": (10.1, 11.2), "risk_base": 0.75},
    "Gafsa":        {"lat_range": (33.8, 34.6),  "lon_range": (8.2,  9.3),  "risk_base": 0.90},
    "Kébili":       {"lat_range": (33.0, 33.8),  "lon_range": (8.5,  9.8),  "risk_base": 0.88},
    "Tozeur":       {"lat_range": (33.6, 34.2),  "lon_range": (7.8,  8.6),  "risk_base": 0.92},
    "Jendouba":     {"lat_range": (36.4, 37.0),  "lon_range": (8.4,  9.2),  "risk_base": 0.60},
    "Béja":         {"lat_range": (36.5, 37.0),  "lon_range": (8.9,  9.6),  "risk_base": 0.55},
    "Le Kef":       {"lat_range": (35.8, 36.5),  "lon_range": (8.4,  9.2),  "risk_base": 0.65},
    "Siliana":      {"lat_range": (35.9, 36.5),  "lon_range": (9.2,  9.9),  "risk_base": 0.58},
    "Kairouan":     {"lat_range": (35.4, 36.1),  "lon_range": (9.6,  10.3), "risk_base": 0.70},
    "Sidi Bouzid":  {"lat_range": (34.7, 35.5),  "lon_range": (9.2,  10.1), "risk_base": 0.78},
    "Kasserine":    {"lat_range": (34.9, 35.7),  "lon_range": (8.4,  9.3),  "risk_base": 0.72},
    "Sousse":       {"lat_range": (35.6, 36.2),  "lon_range": (10.3, 10.8), "risk_base": 0.50},
    "Monastir":     {"lat_range": (35.5, 35.9),  "lon_range": (10.6, 11.0), "risk_base": 0.45},
    "Nabeul":       {"lat_range": (36.4, 36.9),  "lon_range": (10.4, 11.1), "risk_base": 0.40},
    "Bizerte":      {"lat_range": (36.9, 37.4),  "lon_range": (9.4,  10.2), "risk_base": 0.35},
    "Tunis":        {"lat_range": (36.7, 37.0),  "lon_range": (10.1, 10.4), "risk_base": 0.30},
    "Tataouine":    {"lat_range": (31.8, 33.0),  "lon_range": (9.5,  10.5), "risk_base": 0.82},
    "Zaghouan":     {"lat_range": (36.2, 36.7),  "lon_range": (9.9,  10.4), "risk_base": 0.48},
    "Mahdia":       {"lat_range": (35.2, 35.7),  "lon_range": (10.7, 11.1), "risk_base": 0.52},
}

WELL_TYPES = ["irrigation_illegale", "industriel_non_declare", "usage_domestique", "extraction_commerciale"]
DETECTION_METHODS = ["Sentinel-2 NDWI", "Sentinel-1 SAR", "Landsat-8 NDVI", "Multi-spectral fusion"]
STATUSES = ["Très élevé", "Élevé", "Modéré", "Faible"]

def generate_spectral_signature(is_illegal: bool, risk_base: float) -> dict:
    """Génère des indices spectraux réalistes selon le type de puits."""
    if is_illegal:
        # Puits illégaux: NDWI élevé (humidité anormale), NDVI anomalie locale
        ndwi = np.random.uniform(0.15 + risk_base * 0.2, 0.45 + risk_base * 0.15)
        ndvi = np.random.uniform(-0.05, 0.30)   # végétation localement dense (arrosage)
        ndmi = np.random.uniform(0.10, 0.35)
        sar_vv = np.random.uniform(-10, -5)      # forte rétrodiffusion SAR (sol humide)
        sar_vh = np.random.uniform(-17, -12)
        bsi = np.random.uniform(-0.1, 0.15)
        depth_estimate = np.random.uniform(15, 180)
        debit_estimate = np.random.uniform(5, 150)
        # SPI (Solar Panel Index) : faible NIR + faible bleu → panneau PV probable
        # Panneau solaire souvent présent dans zones arides à haut risque (70% * risk_base)
        spi = np.random.uniform(-0.30, -0.04)  # négatif = signature PV
        solar_panel_detected = bool(spi < -0.05 and random.random() < risk_base * 0.70)
        # Zone verte anormale : NDVI > seuil en contexte aride
        green_anomaly = bool(ndvi > 0.12 and random.random() < risk_base * 0.80)
    else:
        # Puits légaux ou zones normales: signatures normales
        ndwi = np.random.uniform(-0.3, 0.05)
        ndvi = np.random.uniform(0.05, 0.50)
        ndmi = np.random.uniform(-0.15, 0.08)
        sar_vv = np.random.uniform(-18, -11)
        sar_vh = np.random.uniform(-24, -17)
        bsi = np.random.uniform(0.10, 0.40)
        depth_estimate = np.random.uniform(40, 120)
        debit_estimate = np.random.uniform(2, 40)
        spi = np.random.uniform(-0.02, 0.15)  # pas de panneau
        solar_panel_detected = False
        green_anomaly = False

    # Signaux de détection (liste des indices qui ont déclenché l'alerte)
    signaux = []
    if green_anomaly:        signaux.append("Zone_verte_NDVI")
    if solar_panel_detected: signaux.append("Panneau_solaire_SPI")
    if ndwi > 0.0:           signaux.append("Humidite_NDWI")

    return {
        "ndwi": round(ndwi, 4),
        "ndvi": round(ndvi, 4),
        "ndmi": round(ndmi, 4),
        "sar_vv_db": round(sar_vv, 2),
        "sar_vh_db": round(sar_vh, 2),
        "bsi": round(bsi, 4),
        "spi": round(spi, 4),
        "profondeur_estimee_m": round(depth_estimate, 1),
        "debit_estime_m3_jour": round(debit_estimate, 1),
        "solar_panel_detected": solar_panel_detected,
        "green_anomaly": green_anomaly,
        "signaux_detection": signaux,
    }

def generate_wells_dataset(n_total: int = 250) -> list:
    """Génère n_total puits avec attributs spectraux réalistes."""
    wells = []
    well_id = 1

    # Distribution des puits par gouvernorat (pondérée par le risque)
    gov_names = list(GOUVERNORATS.keys())
    risk_weights = [GOUVERNORATS[g]["risk_base"] for g in gov_names]
    total_weight = sum(risk_weights)
    gov_counts = {g: max(3, int(n_total * risk_weights[i] / total_weight)) 
                  for i, g in enumerate(gov_names)}

    detection_date_start = datetime(2023, 1, 1)

    for gov_name, count in gov_counts.items():
        gov_info = GOUVERNORATS[gov_name]
        
        for _ in range(count):
            # ~75% illégaux dans les zones à haut risque
            is_illegal = random.random() < gov_info["risk_base"]
            
            lat = random.uniform(*gov_info["lat_range"])
            lon = random.uniform(*gov_info["lon_range"])
            
            spectral = generate_spectral_signature(is_illegal, gov_info["risk_base"])
            
            # Score de risque composite
            risk_score = (
                0.35 * max(0, spectral["ndwi"]) +
                0.25 * max(0, -spectral["sar_vv_db"] / 20) +
                0.20 * max(0, spectral["ndmi"]) +
                0.20 * gov_info["risk_base"]
            )
            risk_score = min(1.0, max(0.0, risk_score))
            
            if risk_score > 0.7:
                risk_label = "Très élevé"
            elif risk_score > 0.5:
                risk_label = "Élevé"
            elif risk_score > 0.3:
                risk_label = "Modéré"
            else:
                risk_label = "Faible"

            detection_date = detection_date_start + timedelta(days=random.randint(0, 730))
            satellite_pass = random.choice(DETECTION_METHODS)
            well_type = random.choice(WELL_TYPES) if is_illegal else "usage_agricole_legal"
            
            well = {
                "id": f"AW-{well_id:04d}",
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(lon, 6), round(lat, 6)]
                },
                "properties": {
                    "id": f"AW-{well_id:04d}",
                    "gouvernorat": gov_name,
                    "statut": "Illégal" if is_illegal else "Légal",
                    "type_puits": well_type,
                    "niveau_risque": risk_label,
                    "score_risque": round(risk_score, 3),
                    "date_detection": detection_date.strftime("%Y-%m-%d"),
                    "satellite": satellite_pass,
                    "ndwi": spectral["ndwi"],
                    "ndvi": spectral["ndvi"],
                    "ndmi": spectral["ndmi"],
                    "sar_vv_db": spectral["sar_vv_db"],
                    "sar_vh_db": spectral["sar_vh_db"],
                    "bsi": spectral["bsi"],
                    "spi": spectral["spi"],
                    "profondeur_estimee_m": spectral["profondeur_estimee_m"],
                    "debit_estime_m3_jour": spectral["debit_estime_m3_jour"],
                    "volume_annuel_m3": round(spectral["debit_estime_m3_jour"] * 365, 0),
                    "impact_economique_dt": round(spectral["debit_estime_m3_jour"] * 365 * 0.15, 0),
                    "verified": random.random() < 0.3,
                    "surface_irriguee_ha": round(random.uniform(0.5, 25) if is_illegal else 0, 1),
                    "solar_panel_detected": spectral["solar_panel_detected"],
                    "green_anomaly": spectral["green_anomaly"],
                    "signaux_detection": spectral["signaux_detection"],
                }
            }
            wells.append(well)
            well_id += 1

    return wells

def create_geojson(wells: list) -> dict:
    """Crée le GeoJSON complet."""
    illegal_wells = [w for w in wells if w["properties"]["statut"] == "Illégal"]
    total_debit = sum(w["properties"]["debit_estime_m3_jour"] for w in illegal_wells)
    
    return {
        "type": "FeatureCollection",
        "metadata": {
            "title": "AquaWatch Tunisia - Puits Détectés par Satellite",
            "description": "Détection automatique de puits illégaux via Sentinel-1/2 + IA",
            "generated_at": datetime.now().isoformat(),
            "total_wells": len(wells),
            "illegal_count": len(illegal_wells),
            "total_debit_m3_jour": round(total_debit, 1),
            "gouvernorats_couverts": len(GOUVERNORATS),
            "satellite_sources": ["Sentinel-1 (SAR)", "Sentinel-2 (MSI)", "Landsat-8"],
            "indices_used": ["NDWI", "NDVI", "NDMI", "BSI", "SAR-VV", "SAR-VH"],
        },
        "features": wells
    }

if __name__ == "__main__":
    print("🛰️  AquaWatch Tunisia - Génération des données...")
    wells = generate_wells_dataset(n_total=250)
    geo = create_geojson(wells)
    
    # Sauvegarder le GeoJSON
    out_path = "../data/wells_detected.geojson"
    import os
    os.makedirs("../data", exist_ok=True)
    
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(geo, f, ensure_ascii=False, indent=2)
    
    # Stats
    illegal = [w for w in wells if w["properties"]["statut"] == "Illégal"]
    print(f"✅ {len(wells)} puits générés — {len(illegal)} illégaux ({len(illegal)/len(wells)*100:.1f}%)")
    print(f"📊 Débit total illégal estimé: {sum(w['properties']['debit_estime_m3_jour'] for w in illegal):,.0f} m³/jour")
    
    # DataFrame résumé
    rows = [w["properties"] for w in wells]
    df = pd.DataFrame(rows)
    print("\n📍 Distribution par gouvernorat (illégaux):")
    print(df[df["statut"]=="Illégal"]["gouvernorat"].value_counts().head(10))
    print(f"\n💾 Données sauvegardées: {out_path}")
