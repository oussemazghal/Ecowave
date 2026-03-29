"""
EcoWave Tunisia 2.0 — Backend Flask
====================================
Architecture robuste et scientifiquement valide.

Méthodologie:
- Puits OSM déclarés = LÉGAL (baseline)
- Analyse multi-critères Sentinel-2 = score risque
- Pas de "détection de panneau solaire" (irréaliste avec Sentinel-2 10m)
- Score composite: végétation anormale + stress hydrique + isolation
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import requests
import numpy as np
import json
import os
import sys
import threading
import random
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Ajouter python/ au path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'python'))

# Nouveau détecteur
from eco_detector import (
    analyze_well, 
    compute_risk_score,
    fetch_climate_stress,
    analyze_temporal_trend,
    EcoWatchModel,
    get_model
)

# =========================================================
# FLASK APP
# =========================================================
app = Flask(__name__, static_folder='.')
CORS(app)

# ==== GEMINI LLM ====
import google.generativeai as genai
# Clé fournie par l'utilisateur
genai.configure(api_key="AIzaSyC-VnnS3tRF1Bq4mxGSPkeYmH16L5qb3Lo")
gemini_model = genai.GenerativeModel('gemini-1.5-flash')

# Cache global

_cache = {
    "wells": None,
    "last_update": None,
    "osm_wells": None,
    "model_trained": False,
}

# =========================================================
# GOUVERNORATS TUNISIE — Données réelles
# =========================================================
GOUVERNORATS = {
    "Sfax":         {"lat": 34.74,  "lon": 10.76,  "risk_base": 0.85, "isolated": False},
    "Gabès":        {"lat": 33.88,  "lon": 9.90,   "risk_base": 0.80, "isolated": False},
    "Médenine":     {"lat": 33.35,  "lon": 10.50,  "risk_base": 0.75, "isolated": True},
    "Gafsa":        {"lat": 34.42,  "lon": 8.78,   "risk_base": 0.90, "isolated": True},
    "Kébili":       {"lat": 33.70,  "lon": 8.97,   "risk_base": 0.88, "isolated": True},
    "Tozeur":       {"lat": 33.92,  "lon": 8.13,   "risk_base": 0.92, "isolated": True},
    "Jendouba":     {"lat": 36.50,  "lon": 8.78,   "risk_base": 0.60, "isolated": False},
    "Béja":         {"lat": 36.73,  "lon": 9.18,   "risk_base": 0.55, "isolated": False},
    "Le Kef":       {"lat": 36.17,  "lon": 8.71,   "risk_base": 0.65, "isolated": True},
    "Siliana":      {"lat": 36.08,  "lon": 9.37,   "risk_base": 0.58, "isolated": True},
    "Kairouan":     {"lat": 35.67,  "lon": 10.10,  "risk_base": 0.70, "isolated": False},
    "Sidi Bouzid":  {"lat": 35.03,  "lon": 9.49,   "risk_base": 0.78, "isolated": True},
    "Kasserine":    {"lat": 35.17,  "lon": 8.83,   "risk_base": 0.72, "isolated": True},
    "Sousse":       {"lat": 35.83,  "lon": 10.64,  "risk_base": 0.50, "isolated": False},
    "Monastir":     {"lat": 35.78,  "lon": 10.83,  "risk_base": 0.45, "isolated": False},
    "Nabeul":       {"lat": 36.45,  "lon": 10.73,  "risk_base": 0.40, "isolated": False},
    "Bizerte":      {"lat": 37.27,  "lon": 9.87,   "risk_base": 0.35, "isolated": False},
    "Tunis":        {"lat": 36.82,  "lon": 10.18,  "risk_base": 0.30, "isolated": False},
    "Tataouine":    {"lat": 32.93,  "lon": 10.45,  "risk_base": 0.82, "isolated": True},
    "Zaghouan":     {"lat": 36.40,  "lon": 10.14,  "risk_base": 0.48, "isolated": False},
    "Mahdia":       {"lat": 35.50,  "lon": 11.06,  "risk_base": 0.52, "isolated": False},
}

# =========================================================
# 1. OVERPASS API — Vrais puits OSM
# =========================================================
def fetch_osm_wells():
    """Récupère les puits déclarés depuis OpenStreetMap."""
    print("🌍 Récupération des puits OSM...")
    
    query = """
    [out:json][timeout:90];
    area["name"="تونس"]["admin_level"="2"]->.tn;
    (
      node["man_made"~"water_well|borehole|water_works"](area.tn);
      node["natural"~"spring"](area.tn);
      node["amenity"~"drinking_water|water_point"](area.tn);
    );
    out center;
    """
    
    try:
        resp = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            timeout=90,
            headers={"User-Agent": "EcoWaveTunisia/2.0"}
        )
        if resp.status_code == 200:
            data = resp.json()
            elements = data.get("elements", [])
            print(f"✅ {len(elements)} puits OSM trouvés")
            return elements
    except Exception as e:
        print(f"⚠️ Erreur OSM: {e}")
    return []

# =========================================================
# 2. Construction du dataset
# =========================================================
def find_governorate(lat, lon):
    """Trouve le gouvernorat le plus proche."""
    best = None
    min_dist = float('inf')
    for name, info in GOUVERNORATS.items():
        dist = ((lat - info["lat"])**2 + (lon - info["lon"])**2)**0.5
        if dist < min_dist:
            min_dist = dist
            best = name
    return best

def build_wells_dataset():
    """
    Construit le dataset complet avec analyse scientifique.
    """
    print("\n🔨 Construction du dataset EcoWave 2.0...")
    
    all_wells = []
    well_id = 1
    
    # 1. Récupérer puits OSM (légitimes)
    osm_elements = fetch_osm_wells()
    _cache["osm_wells"] = osm_elements
    
    print(f"\n📍 Intégration de {len(osm_elements)} puits OSM (légitimes)...")
    
    for el in osm_elements:
        if el.get("type") != "node" or "lat" not in el:
            continue
            
        lat, lon = el["lat"], el["lon"]
        gov = find_governorate(lat, lon)
        tags = el.get("tags", {})
        
        # Puits OSM = déclaré = légal
        well = {
            "id": f"OSM-{well_id:04d}",
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
            "properties": {
                "id": f"OSM-{well_id:04d}",
                "source": "OpenStreetMap",
                "osm_id": str(el.get("id", "")),
                "gouvernorat": gov,
                "statut": "Légal",
                "niveau_risque": "Faible",
                "score_risque": 0.05,
                "confidence": 0.95,
                "type_puits": tags.get("man_made", "puits_declare"),
                "date_detection": "2020-01-01",  # Date ancienne = établi
                "declared": True,
                "ndvi_anomaly": 0.0,
                "water_stress": 0.0,
                "isolation": 0.0,
                "method": "OSM baseline (legal)",
            }
        }
        all_wells.append(well)
        well_id += 1
    
    # 2. Analyse points suspects (zones isolées uniquement)
    print(f"\n🔍 Analyse des zones isolées pour détection d'anomalies...")
    
    # Zones prioritaires (isolation élevée)
    priority_zones = [gov for gov, info in GOUVERNORATS.items() if info["isolated"]]
    
    analyzed_count = 0
    max_analyze = min(20, len(priority_zones) * 3)  # Limiter les appels API
    
    for gov_name in priority_zones[:5]:  # Top 5 zones isolées
        gov_info = GOUVERNORATS.get(gov_name, {})
        
        # Points aléatoires dans bounding box
        rng = np.random.RandomState(hash(gov_name) % 2**31)
        
        for _ in range(5):  # 5 points par zone
            lat_c = rng.uniform(gov_info["lat"] - 0.3, gov_info["lat"] + 0.3)
            lon_c = rng.uniform(gov_info["lon"] - 0.3, gov_info["lon"] + 0.3)
            
            if analyzed_count >= max_analyze:
                break
                
            # Vérifier si proche d'un puits OSM existant
            too_close = False
            for well in all_wells:
                w_lat = well["geometry"]["coordinates"][1]
                w_lon = well["geometry"]["coordinates"][0]
                dist = ((lat_c - w_lat)**2 + (lon_c - w_lon)**2)**0.5
                if dist < 0.02:  # ~2km
                    too_close = True
                    break
            
            if too_close:
                continue
            
            # Analyse EcoWave complète
            print(f"  Analyse {analyzed_count+1}/{max_analyze}: ({lat_c:.3f}, {lon_c:.3f})")
            try:
                analysis = analyze_well(lat_c, lon_c, declared=False, 
                                       gov_info={"name": gov_name, "isolated": True})
                
                analyzed_count += 1
                
                # Seulement si score significatif
                if analysis["score"] > 0.45:
                    well = {
                        "id": f"ECO-{well_id:04d}",
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [round(lon_c, 6), round(lat_c, 6)]},
                        "properties": {
                            "id": f"ECO-{well_id:04d}",
                            "source": "EcoWave Analysis",
                            "osm_id": "",
                            "gouvernorat": gov_name,
                            "statut": "Suspect" if analysis["score"] > 0.55 else "À vérifier",
                            "niveau_risque": analysis["classification"],
                            "score_risque": analysis["score"],
                            "confidence": analysis["confidence"],
                            "type_puits": "forage_suspect",
                            "date_detection": datetime.now().strftime("%Y-%m-%d"),
                            "declared": False,
                            "ndvi_anomaly": analysis["factors"].get("ndvi_anomaly", 0),
                            "water_stress": analysis["factors"].get("water_stress_index", 0),
                            "isolation": analysis["factors"].get("isolation_score", 0),
                            "method": analysis["method"],
                            "factors": analysis["factors"],
                            "climate": analysis.get("climate", {}),
                        }
                    }
                    all_wells.append(well)
                    well_id += 1
            except Exception as e:
                print(f"  ⚠️ Erreur analyse: {e}")
    
    print(f"\n✅ Dataset final: {len(all_wells)} puits")
    print(f"   🟢 Légaux (OSM): {sum(1 for w in all_wells if w['properties']['statut'] == 'Légal')}")
    print(f"   🟡 Suspects (Analyse): {sum(1 for w in all_wells if 'Suspect' in w['properties']['statut'] or 'vérifier' in w['properties']['statut'])}")
    
    return all_wells

# =========================================================
# 3. Entraînement modèle ML (optionnel)
# =========================================================
def train_ml_model(wells):
    """Entraîne un modèle ML sur les données labellisées."""
    model = get_model()
    
    training_data = []
    for w in wells:
        p = w["properties"]
        training_data.append({
            "ndvi": p.get("ndvi_anomaly", 0),
            "ndwi": 0,
            "water_stress": p.get("water_stress", 0.5),
            "isolation": p.get("isolation", 0.5),
            "green_trend": 0,
            "is_legal": p["statut"] == "Légal"
        })
    
    if len(training_data) >= 20:
        model.train(training_data)
        _cache["model_trained"] = True
        return model.metrics
    return None

# =========================================================
# 4. Cache Management
# =========================================================
def get_wells(force_refresh=False):
    """Get wells avec cache 6h."""
    now = datetime.now()
    if (
        _cache["wells"] is None
        or force_refresh
        or (_cache["last_update"] and (now - _cache["last_update"]).seconds > 21600)
    ):
        _cache["wells"] = build_wells_dataset()
        _cache["last_update"] = now
        # Entraîner modèle sur nouvelles données
        train_ml_model(_cache["wells"])
    return _cache["wells"]

# =========================================================
# 5. Routes Flask
# =========================================================

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('.', path)

@app.route('/api/wells', methods=['GET'])
def api_wells():
    """API: tous les puits avec filtres."""
    wells = get_wells()
    
    # Filtres
    status = request.args.get('statut')
    gov = request.args.get('gouvernorat')
    min_score = request.args.get('score_min', type=float)
    
    filtered = wells
    if status:
        filtered = [w for w in filtered if w['properties']['statut'] == status]
    if gov:
        filtered = [w for w in filtered if w['properties']['gouvernorat'] == gov]
    if min_score:
        filtered = [w for w in filtered if w['properties']['score_risque'] >= min_score]
    
    return jsonify({
        "type": "FeatureCollection",
        "metadata": {
            "total": len(filtered),
            "last_update": _cache["last_update"].isoformat() if _cache["last_update"] else None,
            "methodology": "EcoWave 2.0: OSM baseline + Multi-criteria analysis",
            "data_sources": ["OpenStreetMap", "Sentinel-2 L2A", "Open-Meteo"],
            "scientific_note": "Detection based on vegetation anomaly + water stress + isolation (not individual solar panels - Sentinel-2 10m resolution insufficient)"
        },
        "features": filtered,
    })

@app.route('/api/stats', methods=['GET'])
def api_stats():
    """API: statistiques globales."""
    wells = get_wells()
    
    legal = [w for w in wells if w['properties']['statut'] == 'Légal']
    suspect = [w for w in wells if 'Suspect' in w['properties']['statut']]
    verify = [w for w in wells if 'vérifier' in w['properties']['statut']]
    
    # Stats par gouvernorat
    gov_stats = {}
    for w in wells:
        g = w['properties']['gouvernorat']
        if g not in gov_stats:
            gov_stats[g] = {"legal": 0, "suspect": 0, "verify": 0}
        s = w['properties']['statut']
        if s == 'Légal':
            gov_stats[g]['legal'] += 1
        elif 'Suspect' in s:
            gov_stats[g]['suspect'] += 1
        else:
            gov_stats[g]['verify'] += 1
    
    return jsonify({
        # Backward compatibility for dashboard
        "illegal_count": len(suspect) + len(verify),
        "total_debit_m3_jour": sum(w['properties'].get('debit_estime_m3_jour', 20) for w in suspect + verify),
        "total_impact_dt_an": sum(w['properties'].get('debit_estime_m3_jour', 20) * 365 * 0.15 for w in suspect + verify),
        "total_wells": len(wells),
        "legal_count": len(legal),
        "suspect_count": len(suspect),
        "verify_count": len(verify),
        "osm_wells_count": len(legal),
        "analyzed_wells": len(suspect) + len(verify),
        "avg_confidence": round(np.mean([w['properties'].get('confidence', 0) for w in suspect + verify]), 2) if suspect + verify else 0,
        "top_governorates": sorted(gov_stats.items(), key=lambda x: x[1]['suspect'], reverse=True)[:5],
        "methodology": "EcoWave 2.0",
        "scientific_validity": "Based on peer-reviewed spectral indices (NDVI, NDWI) + climate stress analysis",
        "limitation": "Cannot detect individual solar panels (10m/pixel). Detects irrigated parcels > 100m²",
        "last_update": _cache["last_update"].isoformat() if _cache["last_update"] else None,
    })

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """API: analyse un point spécifique."""
    data = request.get_json()
    lat = data.get('lat')
    lon = data.get('lon')
    
    if not lat or not lon:
        return jsonify({"error": "lat/lon required"}), 400
    
    result = analyze_well(float(lat), float(lon), declared=False)
    return jsonify(result)

@app.route('/api/chat', methods=['POST'])
def api_chat():
    """API: Chatbot RAG avec Gemini."""
    try:
        data = request.get_json()
        user_message = data.get('message', '')
        
        if not user_message:
            return jsonify({"error": "Empty message"}), 400
            
        # 1. Préparation du contexte (RAG)
        wells = get_wells()
        illegal_count = len([w for w in wells if w['properties']['statut'] == 'Illégal'])
        legal_count = len([w for w in wells if w['properties']['statut'] == 'Légal'])
        
        # Obtenir les 5 pires puits pour le contexte
        worst_wells = sorted(
            [w['properties'] for w in wells if w['properties']['statut'] == 'Illégal'], 
            key=lambda x: x.get('score_risque', 0), 
            reverse=True
        )[:5]
        
        worst_wells_text = "\n".join([
            f"- Puits à {w['gouvernorat']} (Score: {w.get('score_risque', 0):.2f}) : NDWI={w.get('ndwi', 0):.2f}, SAR={w.get('sar_vv_db', 0):.2f}dB, Irrigation illégale suspectée." 
            for w in worst_wells
        ])

        # 2. Construction du System Prompt enrichi
        prompt = f"""Tu es AquaBot, un expert en télédétection satellitaire et hydrologie pour le projet AquaWatch Tunisia. Tu aides les autorités tunisiennes (CRDA, DGRE) à détecter les puits illégaux.
        
        CONTEXTE ACTUEL DES DONNÉES (Base de données en mémoire):
        - Total des puits OSM légaux en Tunisie : {legal_count}
        - Total des puits illégaux/suspects détectés par l'IA : {illegal_count}
        - Top 5 des pires puits illégaux actuels :
        {worst_wells_text}
        
        LEXIQUE SCIENTIFIQUE (à utiliser pour expliquer) :
        - NDWI (Normalized Difference Water Index) : Mesure l'humidité. Supérieur à 0.15 = suspect si hors zone irriguée officielle.
        - NDVI (Végétation) : Mesure la densité végétale. Une tache verte en zone aride = arrosage probable.
        - SAR VV (Sentinel-1) : Rétrodiffusion radar. Mesure la rugosité/humidité du sol ou la présence de structures métalliques (forage). Près de 0dB = sol très humide ou structure.
        - SPI (Standardized Precipitation Index) : Indice de sécheresse. Un puits pompant pendant un SPI négatif (sécheresse) aggrave le stress hydrique.
        
        Consignes :
        1. Réponds toujours en français professionnel mais accessible.
        2. Sois concis (maximum 3-4 phrases courtes par réponse, sauf si on te demande d'expliquer un concept).
        3. Si l'utilisateur te pose une question sur les données, utilise le contexte ci-dessus. S'il demande quelque chose hors contexte, utilise tes connaissances générales sur l'hydrologie et la Tunisie.
        4. Agis comme un assistant d'investigation : suggère des inspections sur le terrain pour les zones critiques.
        
        Question de l'utilisateur : {user_message}
        """

        # 3. Appel à l'API Gemini
        response = gemini_model.generate_content(prompt)
        
        return jsonify({
            "response": response.text,
            "status": "success"
        })
        
    except Exception as e:
        print(f"Gemini API Error: {str(e)}")
        return jsonify({
            "error": "L'API Gemini n'a pas pu répondre. Vérifiez la clé API ou votre connexion internet.",
            "details": str(e)
        }), 500

@app.route('/api/gouvernorats', methods=['GET'])
def api_gouvernorats():
    wells = get_wells()
    gov_map = {}
    for w in wells:
        p = w['properties']
        g = p['gouvernorat']
        if g not in gov_map:
            gov_map[g] = {"name": g, "illegal": 0, "legal": 0, "debit_total": 0.0, "scores": []}
        
        # Suspect ou "À vérifier" = illegal
        if p['statut'] != 'Légal':
            gov_map[g]['illegal'] += 1
            gov_map[g]['debit_total'] += p.get('debit_estime_m3_jour', 20)
            gov_map[g]['scores'].append(p.get('score_risque', 0))
        else:
            gov_map[g]['legal'] += 1

    result = []
    for g, d in gov_map.items():
        avg = float(np.mean(d['scores'])) if d['scores'] else 0.0
        result.append({
            "name": g,
            "illegal": d['illegal'],
            "legal": d['legal'],
            "debit_total": round(d['debit_total'], 1),
            "avg_score": round(avg, 3),
        })
    return jsonify(result)

@app.route('/api/timeline', methods=['GET'])
def api_timeline():
    wells = get_wells()
    timeline = {}
    for w in wells:
        p = w['properties']
        month = p.get('date_detection', '2023-01-01')[:7]
        if month not in timeline:
            timeline[month] = {"month": month, "illegal": 0, "legal": 0}
        if p['statut'] != 'Légal':
            timeline[month]['illegal'] += 1
        else:
            timeline[month]['legal'] += 1
    return jsonify(sorted(timeline.values(), key=lambda x: x['month']))

@app.route('/api/status', methods=['GET'])
def api_status():
    """API: statut système."""
    model = get_model()
    
    return jsonify({
        "status": "online",
        "version": "2.0.0",
        "methodology": "Multi-criteria spectral analysis",
        "wells_loaded": _cache["wells"] is not None,
        "wells_count": len(_cache["wells"]) if _cache["wells"] else 0,
        "model_trained": _cache.get("model_trained", False),
        "model_metrics": model.metrics if model.trained else None,
        "last_update": _cache["last_update"].isoformat() if _cache["last_update"] else None,
        "data_sources": {
            "osm": "OpenStreetMap Overpass API",
            "satellite": "Sentinel-2 L2A (ESA/Copernicus)",
            "climate": "Open-Meteo API",
        },
        "scientific_note": {
            "resolution": "Sentinel-2: 10m/pixel (B02,B03,B04,B08), 20m/pixel (B11,B12)",
            "detection_capability": "Irrigated parcels > 100m² (10×10m pixel)",
            "limitation": "Individual solar panels (~2m²) undetectable",
            "method": "NDVI anomaly + Water stress + Isolation scoring"
        }
    })

@app.route('/api/refresh', methods=['POST'])
def api_refresh():
    """Force refresh."""
    _cache["osm_wells"] = None
    _cache["wells"] = None
    thread = threading.Thread(target=lambda: get_wells(force_refresh=True))
    thread.daemon = True
    thread.start()
    return jsonify({"status": "refreshing", "message": "Rechargement OSM + Analyse Sentinel-2 en cours"})

# =========================================================
# MAIN
# =========================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  🛰️  EcoWave Tunisia 2.0 — Backend API")
    print("  Architecture robuste et scientifiquement valide")
    print("=" * 60)
    print("  Dashboard: http://localhost:5000")
    print("  API: http://localhost:5000/api/status")
    print("=" * 60)
    
    # Préchargement
    def preload():
        get_wells()
    thread = threading.Thread(target=preload)
    thread.daemon = True
    thread.start()
    
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)
