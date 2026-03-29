"""
EcoWave Tunisia 2.0 — Détection Scientifique de Forages Illégaux
================================================================
Architecture robuste basée sur des indicateurs multi-critères vérifiables.

Méthodologie:
  1. Données OSM réelles = puits déclarés (baseline LÉGAL)
  2. Analyse temporelle Sentinel-2 (tendances NDVI/NDWI sur 2 ans)
  3. Indice de stress hydrique (Open-Meteo API)
  4. Score d'isolation (distance aux zones habitées)
  5. Modèle ML supervisé avec validation réelle (train/test split)

Résolution spatiale Sentinel-2: 10m/pixel
→ Détection possible: Parcelles irriguées > 100m² (10×10m)
→ Détection impossible: Panneaux solaires individuels (< 5m²)

Score composite (0-1):
  - NDVI_Anomaly: végétation anormale en zone aride (weight: 0.35)
  - Water_Stress_Index: irrigation quand sécheresse (weight: 0.25)
  - Isolation_Score: zone éloignée des services (weight: 0.20)
  - Historical_Trend: apparition soudaine de verdure (weight: 0.20)
"""

import requests
import numpy as np
import json
import os
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import warnings
import logging
import joblib
warnings.filterwarnings('ignore')

# ── Constantes ──────────────────────────────────────────────────────────────
STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
CACHE_FILE = os.path.join(os.path.dirname(__file__), "eco_cache.json")

# Seuils scientifiques (basés sur littérature)
NDVI_GREEN_THRESHOLD = 0.35      # Végétation active
NDVI_ARID_THRESHOLD = 0.10     # Zone normalement aride
NDWI_WATER_THRESHOLD = 0.20    # Présence d'eau/humidité
CONFIDENCE_HIGH = 0.75
CONFIDENCE_MEDIUM = 0.50

# ── Cache ───────────────────────────────────────────────────────────────────
_eco_cache = {}

def load_cache():
    global _eco_cache
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                _eco_cache = json.load(f)
        except:
            _eco_cache = {}

def save_cache():
    with open(CACHE_FILE, "w") as f:
        json.dump(_eco_cache, f, indent=2)

load_cache()

# ── 1. Recherche scènes Sentinel-2 ───────────────────────────────────────────
def search_sentinel_scenes(lat, lon, months=6, max_cloud=25):
    """
    Récupère plusieurs scènes pour analyse temporelle.
    Retourne liste de items triés par date (plus récent d'abord).
    """
    cache_key = f"scenes_{lat:.3f}_{lon:.3f}_{months}"
    if cache_key in _eco_cache:
        return _eco_cache[cache_key]
    
    d_lat = 5 / 111.0  # 5km buffer
    d_lon = 5 / (111.0 * np.cos(np.radians(lat)))
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30*months)
    
    url = f"{STAC_URL}/collections/{COLLECTION}/items"
    params = {
        "bbox": f"{lon-d_lon},{lat-d_lat},{lon+d_lon},{lat+d_lat}",
        "datetime": f"{start_date.strftime('%Y-%m-%d')}T00:00:00Z/{end_date.strftime('%Y-%m-%d')}T23:59:59Z",
        "limit": 20,
        "sortby": "-datetime",
    }
    
    try:
        resp = requests.get(url, params=params, timeout=20)
        if resp.status_code == 200:
            items = resp.json().get("features", [])
            # Filtrer nuages
            filtered = [item for item in items 
                       if item.get("properties", {}).get("eo:cloud_cover", 100) < max_cloud]
            _eco_cache[cache_key] = filtered[:10]  # Max 10 scènes
            save_cache()
            return filtered[:10]
    except Exception as e:
        print(f"  ⚠️ Erreur STAC: {e}")
    return []

# ── 2. Extraction des indices spectraux ──────────────────────────────────────
def extract_pixel_value(asset_url, lat, lon):
    """Extrait valeur médiane d'un patch 50m autour du point."""
    try:
        import rasterio
        from rasterio.windows import from_bounds
        from rasterio.crs import CRS
        from rasterio.warp import transform_bounds
        
        # Patch ~50m
        d_lat = 0.00045  # ~50m
        d_lon = 0.00045 / np.cos(np.radians(lat))
        
        with rasterio.open(asset_url) as src:
            crs_wgs84 = CRS.from_epsg(4326)
            bounds = transform_bounds(crs_wgs84, src.crs, 
                                     lon-d_lon, lat-d_lat, 
                                     lon+d_lon, lat+d_lat)
            window = from_bounds(*bounds, transform=src.transform)
            data = src.read(1, window=window)
            data = data[data > 0]  # Ignorer nodata
            
            if len(data) == 0:
                return None
            return float(np.median(data))  # Médiane plus robuste que moyenne
    except Exception as e:
        logging.error(f"Erreur d'extraction Rasterio: {e}")
        return None

def compute_spectral_indices(lat, lon, scene_item):
    """
    Calcule NDVI, NDWI, BSI à partir d'une scène Sentinel-2.
    """
    assets = scene_item.get("assets", {})
    
    band_map = {"B04": "red", "B08": "nir", "B03": "green", 
                "B02": "blue", "B11": "swir", "B12": "swir2"}
    
    bands = {}
    for sentinel_band, alias in band_map.items():
        for key in [sentinel_band, sentinel_band.lower(), alias]:
            if key in assets:
                url = assets[key].get("href", "")
                if url:
                    val = extract_pixel_value(url, lat, lon)
                    if val:
                        bands[alias] = val / 10000.0  # Normaliser
                    break
    
    if len(bands) < 4:
        return None
    
    eps = 1e-6
    red = bands.get("red", 0.1)
    nir = bands.get("nir", 0.15)
    green = bands.get("green", 0.1)
    blue = bands.get("blue", 0.05)
    swir = bands.get("swir", 0.1)
    
    return {
        "ndvi": (nir - red) / (nir + red + eps),
        "ndwi": (green - nir) / (green + nir + eps),
        "ndmi": (nir - swir) / (nir + swir + eps),
        "bsi": ((swir + red) - (nir + blue)) / ((swir + red) + (nir + blue) + eps),
        "date": scene_item.get("properties", {}).get("datetime", "")[:10],
        "cloud": scene_item.get("properties", {}).get("eo:cloud_cover", 0)
    }

# ── 3. Analyse temporelle ───────────────────────────────────────────────────
def analyze_temporal_trend(lat, lon, months=6):
    """
    Analyse l'évolution temporelle des indices.
    Retourne: tendance NDVI (détection d'irrigation soudaine).
    """
    cache_key = f"trend_{lat:.4f}_{lon:.4f}_{months}"
    if cache_key in _eco_cache:
        return _eco_cache[cache_key]
    
    scenes = search_sentinel_scenes(lat, lon, months)
    if len(scenes) < 3:
        return None
    
    results = []
    for scene in scenes:
        indices = compute_spectral_indices(lat, lon, scene)
        if indices:
            results.append(indices)
    
    if len(results) < 3:
        return None
    
    # Trier par date
    results.sort(key=lambda x: x["date"])
    
    # Calculer tendance NDVI (dernier - premier)
    ndvi_values = [r["ndvi"] for r in results]
    ndwi_values = [r["ndwi"] for r in results]
    
    trend = {
        "ndvi_first": ndvi_values[-1],  # Plus récent
        "ndvi_max": max(ndvi_values),
        "ndvi_mean": np.mean(ndvi_values),
        "ndvi_std": np.std(ndvi_values),
        "ndwi_first": ndwi_values[-1],
        "ndwi_max": max(ndwi_values),
        "scenes_count": len(results),
        "trend_direction": "increasing" if ndvi_values[-1] > ndvi_values[0] else "stable/decreasing",
        "data": results[:3]  # 3 dernières scènes pour affichage
    }
    
    _eco_cache[cache_key] = trend
    save_cache()
    return trend

# ── 4. Données climatiques (proxy de stress hydrique) ───────────────────────
def fetch_climate_stress(lat, lon):
    """
    Récupère données Open-Meteo pour calculer stress hydrique.
    Retourne indice 0-1 (0 = pas de stress, 1 = sévère).
    """
    cache_key = f"climate_{lat:.2f}_{lon:.2f}"
    if cache_key in _eco_cache:
        return _eco_cache[cache_key]
    
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "precipitation_sum,et0_fao_evapotranspiration,soil_moisture_0_to_7cm_mean",
        "past_days": 90,
        "forecast_days": 1,
        "timezone": "Africa/Tunis",
    }
    
    try:
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            daily = data.get("daily", {})
            
            precip = np.mean([v for v in daily.get("precipitation_sum", []) if v is not None])
            et0 = np.mean([v for v in daily.get("et0_fao_evapotranspiration", []) if v is not None])
            soil = np.mean([v for v in daily.get("soil_moisture_0_to_7cm_mean", []) if v is not None])
            
            # Indice de stress: Évapotranspiration >> Précipitations
            water_deficit = max(0, et0 - precip)
            stress_index = min(1.0, water_deficit / max(et0, 0.1))
            
            result = {
                "precip_3m_mm": round(precip, 1),
                "et0_3m_mm": round(et0, 1),
                "soil_moisture": round(soil, 3),
                "water_stress_index": round(stress_index, 3),
                "drought_level": "severe" if stress_index > 0.7 else "moderate" if stress_index > 0.4 else "low"
            }
            _eco_cache[cache_key] = result
            save_cache()
            return result
    except Exception as e:
        print(f"  ⚠️ Erreur climate: {e}")
    
    return {"water_stress_index": 0.5, "drought_level": "unknown"}

# ── 5. Score d'isolation (proxy distance services) ────────────────────────────
def compute_isolation_score(lat, lon, gov_info=None):
    """
    Score 0-1 basé sur l'éloignement des zones habitées.
    En Tunisie, forages isolés = plus suspects.
    """
    if gov_info:
        # Zones du sud très isolées
        isolated_govs = ["Tataouine", "Tozeur", "Kébili", "Gafsa", "Tataouine"]
        if gov_info.get("name") in isolated_govs:
            return 0.8
        # Zones côtières moins isolées
        coastal = ["Tunis", "Sousse", "Monastir", "Nabeul", "Bizerte", "Sfax"]
        if gov_info.get("name") in coastal:
            return 0.3
    
    # Valeur par défaut basée sur latitude (sud = plus isolé)
    base_isolation = max(0, (34.0 - lat) / 5.0)  # Normalisé 0-1
    return min(1.0, base_isolation)

# ── 6. Calcul du score composite ─────────────────────────────────────────────
def compute_risk_score(lat, lon, gov_info=None, is_declared=False):
    """
    Calcule le score de risque composite (0-1) basé sur:
    - Anomalie végétation (NDVI élevé en zone aride)
    - Stress hydrique (irrigation quand sécheresse)
    - Isolation (zone éloignée)
    - Tendance temporelle (apparition soudaine)
    """
    print(f"  🔍 Analyse ({lat:.3f}, {lon:.3f})...")
    
    # Si puits déclaré OSM = légal par définition
    if is_declared:
        return {
            "score": 0.05,
            "confidence": 0.95,
            "classification": "Légal (OSM)",
            "factors": {"declared": True},
            "method": "OpenStreetMap"
        }
    
    # Analyse satellite
    temporal = analyze_temporal_trend(lat, lon, months=4)
    climate = fetch_climate_stress(lat, lon)
    isolation = compute_isolation_score(lat, lon, gov_info)
    
    if not temporal:
        return {
            "score": 0.3,
            "confidence": 0.3,
            "classification": "Inconnu (données indisponibles)",
            "factors": {},
            "method": "Fallback"
        }
    
    # Facteurs individuels
    # 1. Anomalie NDVI: végétation anormale pour la zone
    ndvi_anomaly = max(0, (temporal["ndvi_first"] - NDVI_ARID_THRESHOLD) / 
                      (NDVI_GREEN_THRESHOLD - NDVI_ARID_THRESHOLD))
    
    # 2. Stress hydrique: irrigation suspecte si sécheresse
    water_stress = climate.get("water_stress_index", 0.5)
    irrigation_suspicion = ndvi_anomaly * water_stress  # Végétation + sécheresse = suspect
    
    # 3. Tendance: apparition récente de verdure
    recent_greening = 1.0 if temporal["trend_direction"] == "increasing" else 0.5
    
    # 4. NDWI: humidité du sol anormale
    water_anomaly = max(0, temporal["ndwi_first"] / 0.3)  # Normalisé
    
    # Score pondéré
    score = (
        0.35 * ndvi_anomaly +      # Végétation anormale
        0.25 * irrigation_suspicion + # Irrigation en période de stress
        0.20 * recent_greening +    # Apparition récente
        0.15 * isolation +          # Zone isolée
        0.05 * water_anomaly        # Humidité sol
    )
    
    score = min(1.0, max(0.0, score))
    
    # Confiance basée sur qualité des données
    confidence = min(1.0, temporal["scenes_count"] / 5.0) * 0.8 + 0.2
    
    # Classification
    if score > 0.70:
        classification = "Risque Très Élevé"
    elif score > 0.55:
        classification = "Risque Élevé"
    elif score > 0.35:
        classification = "Risque Modéré"
    else:
        classification = "Risque Faible"
    
    return {
        "score": round(score, 3),
        "confidence": round(confidence, 2),
        "classification": classification,
        "factors": {
            "ndvi_anomaly": round(ndvi_anomaly, 3),
            "ndvi_current": round(temporal["ndvi_first"], 3),
            "water_stress_index": round(water_stress, 3),
            "isolation_score": round(isolation, 2),
            "recent_greening": round(recent_greening, 2),
            "irrigation_suspicion": round(irrigation_suspicion, 3)
        },
        "temporal_data": temporal,
        "climate": climate,
        "method": "Multi-criteria analysis (Sentinel-2 + Climate)"
    }

# ── 7. Modèle ML supervisé (optionnel, pour prédiction) ──────────────────────
class EcoWatchModel:
    """
    Modèle ML entraîné sur données labellisées (OSM declared = legal).
    """
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.trained = False
        self.metrics = {}
        self.model_path = os.path.join(os.path.dirname(__file__), "eco_model.joblib")
        if os.path.exists(self.model_path):
            try:
                data = joblib.load(self.model_path)
                self.model = data.get("model")
                self.scaler = data.get("scaler")
                self.metrics = data.get("metrics", {})
                self.trained = True
                print("✅ Modèle ML chargé depuis le disque")
            except Exception as e:
                logging.error(f"Erreur de chargement du modèle: {e}")
    
    def train(self, training_data):
        """
        Entraîne sur liste de dicts avec keys: lat, lon, ndvi, ndwi, 
        water_stress, isolation, is_legal (bool)
        """
        if len(training_data) < 10:
            print("⚠️ Pas assez de données d'entraînement")
            return False
        
        X = []
        y = []
        for d in training_data:
            features = [
                d.get("ndvi", 0),
                d.get("ndwi", 0),
                d.get("water_stress", 0.5),
                d.get("isolation", 0.5),
                d.get("green_trend", 0)
            ]
            X.append(features)
            y.append(0 if d.get("is_legal", False) else 1)  # 1 = illégal
        
        X = np.array(X)
        y = np.array(y)
        
        if len(np.unique(y)) < 2:
            print("⚠️ Impossible d'entraîner le modèle ML : il manque une classe (0 puits suspects générés ou détectés). Contournement activé.")
            return False
            
        # Train/test split réel
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        # Entraînement
        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc = self.scaler.transform(X_test)
        
        self.model = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
        )
        self.model.fit(X_train_sc, y_train)
        
        # Validation
        y_pred = self.model.predict(X_test_sc)
        y_proba = self.model.predict_proba(X_test_sc)[:, 1]
        
        self.metrics = {
            "accuracy": round(self.model.score(X_test_sc, y_test), 3),
            "auc_roc": round(roc_auc_score(y_test, y_proba), 3),
            "f1": round(f1_score(y_test, y_pred), 3),
            "n_train": len(X_train),
            "n_test": len(X_test)
        }
        
        try:
            joblib.dump({"model": self.model, "scaler": self.scaler, "metrics": self.metrics}, self.model_path)
            print("💾 Modèle sauvegardé avec succès.")
        except Exception as e:
            logging.error(f"Erreur sauvegarde modèle: {e}")
        
        self.trained = True
        print(f"✅ Modèle entraîné: Accuracy={self.metrics['accuracy']}, AUC={self.metrics['auc_roc']}")
        return True
    
    def predict(self, features_dict):
        """Prédit probabilité illégal pour un point."""
        if not self.trained:
            return None
        
        X = [[
            features_dict.get("ndvi", 0),
            features_dict.get("ndwi", 0),
            features_dict.get("water_stress", 0.5),
            features_dict.get("isolation", 0.5),
            features_dict.get("green_trend", 0)
        ]]
        X_sc = self.scaler.transform(X)
        proba = self.model.predict_proba(X_sc)[0][1]
        return round(proba, 3)

# Instance globale
_eco_model = EcoWatchModel()

def get_model():
    return _eco_model

# ── 8. Fonctions utilitaires pour app.py ────────────────────────────────────
def analyze_well(lat, lon, declared=False, gov_info=None):
    """
    API principale: analyse complète d'un point.
    Retourne dict avec score, facteurs, métadonnées.
    """
    result = compute_risk_score(lat, lon, gov_info, declared)
    
    # Ajouter coordonnées
    result["lat"] = lat
    result["lon"] = lon
    result["analyzed_at"] = datetime.now().isoformat()
    
    return result

if __name__ == "__main__":
    # Test
    print("="*60)
    print("EcoWave Tunisia 2.0 — Test d'analyse")
    print("="*60)
    
    # Test sur Gafsa (zone à risque)
    result = analyze_well(34.42, 8.78, declared=False, 
                         gov_info={"name": "Gafsa", "risk_base": 0.90})
    print(f"\n📊 Score: {result['score']}")
    print(f"📊 Classification: {result['classification']}")
    print(f"📊 Confiance: {result['confidence']}")
    print(f"📊 Méthode: {result['method']}")
    print(f"\n🔍 Facteurs:")
    for k, v in result['factors'].items():
        print(f"   {k}: {v}")
