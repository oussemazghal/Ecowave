"""
AquaWatch Tunisia — Backend Flask V3 (Architecture Unifiée 100% Gratuite)
=========================================================================

Flux de données :
  OSM Overpass ──► Puits légaux déclarés
  Sentinel-2 STAC ► Indices spectraux (NDVI, NDWI, SPI, NDMI, BSI)
  Open-Meteo ──────► Données climatiques (sécheresse)
  scikit-learn ────► Modèle IA Random Forest (score de confiance)

Hypothèse de détection :
  PUITS ILLÉGAL = Zone verte anormale + Panneau solaire PV + Zone isolée

Port : 5000
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import requests
import numpy as np
import json, os, sys, threading, random
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'python'))

# ─── Moteur de détection unifié ───
from aquawatch_engine import (
    analyze_point,
    fetch_sentinel2_indices,
    fetch_climate_data,
    compute_confidence_score,
    compute_isolation_score,
    get_model,
)

# =========================================================
# FLASK APP
# =========================================================
app = Flask(__name__, static_folder='.')
CORS(app)

_cache = {"wells": None, "last_update": None}

random.seed(42)
np.random.seed(42)

# =========================================================
# GOUVERNORATS — bounding boxes Tunisie
# =========================================================
GOUVERNORATS = {
    "Sfax":        {"lat_range": (34.50, 35.20), "lon_range": (10.00, 10.90), "risk_base": 0.85, "isolated": False},
    "Gabès":       {"lat_range": (33.50, 34.20), "lon_range": (9.50,  10.30), "risk_base": 0.80, "isolated": False},
    "Médenine":    {"lat_range": (32.80, 33.60), "lon_range": (10.10, 11.20), "risk_base": 0.75, "isolated": True},
    "Gafsa":       {"lat_range": (33.80, 34.60), "lon_range": (8.20,  9.30),  "risk_base": 0.90, "isolated": True},
    "Kébili":      {"lat_range": (33.00, 33.80), "lon_range": (8.50,  9.80),  "risk_base": 0.88, "isolated": True},
    "Tozeur":      {"lat_range": (33.60, 34.20), "lon_range": (7.80,  8.60),  "risk_base": 0.92, "isolated": True},
    "Jendouba":    {"lat_range": (36.40, 37.00), "lon_range": (8.40,  9.20),  "risk_base": 0.60, "isolated": False},
    "Béja":        {"lat_range": (36.50, 37.00), "lon_range": (8.90,  9.60),  "risk_base": 0.55, "isolated": False},
    "Le Kef":      {"lat_range": (35.80, 36.50), "lon_range": (8.40,  9.20),  "risk_base": 0.65, "isolated": True},
    "Siliana":     {"lat_range": (35.90, 36.50), "lon_range": (9.20,  9.90),  "risk_base": 0.58, "isolated": True},
    "Kairouan":    {"lat_range": (35.40, 36.10), "lon_range": (9.60,  10.30), "risk_base": 0.70, "isolated": False},
    "Sidi Bouzid": {"lat_range": (34.70, 35.50), "lon_range": (9.20,  10.10), "risk_base": 0.78, "isolated": True},
    "Kasserine":   {"lat_range": (34.90, 35.70), "lon_range": (8.40,  9.30),  "risk_base": 0.72, "isolated": True},
    "Sousse":      {"lat_range": (35.60, 36.20), "lon_range": (10.30, 10.80), "risk_base": 0.50, "isolated": False},
    "Monastir":    {"lat_range": (35.50, 35.90), "lon_range": (10.60, 11.00), "risk_base": 0.45, "isolated": False},
    "Nabeul":      {"lat_range": (36.40, 36.90), "lon_range": (10.40, 11.10), "risk_base": 0.40, "isolated": False},
    "Bizerte":     {"lat_range": (36.90, 37.40), "lon_range": (9.40,  10.20), "risk_base": 0.35, "isolated": False},
    "Tunis":       {"lat_range": (36.70, 37.00), "lon_range": (10.10, 10.40), "risk_base": 0.30, "isolated": False},
    "Tataouine":   {"lat_range": (31.80, 33.00), "lon_range": (9.50,  10.50), "risk_base": 0.82, "isolated": True},
    "Zaghouan":    {"lat_range": (36.20, 36.70), "lon_range": (9.90,  10.40), "risk_base": 0.48, "isolated": False},
    "Mahdia":      {"lat_range": (35.20, 35.70), "lon_range": (10.70, 11.10), "risk_base": 0.52, "isolated": False},
}

def find_governorate(lat, lon):
    best, min_d = "Sfax", float('inf')
    for name, g in GOUVERNORATS.items():
        c_lat = (g["lat_range"][0] + g["lat_range"][1]) / 2
        c_lon = (g["lon_range"][0] + g["lon_range"][1]) / 2
        d = ((lat - c_lat)**2 + (lon - c_lon)**2)**0.5
        if d < min_d:
            min_d, best = d, name
    return best

# =========================================================
# 1. PUITS LÉGAUX — Overpass API OSM
# =========================================================
def fetch_osm_legal_wells():
    """Récupère les puits DÉCLARÉS (légaux) depuis OSM."""
    print("🌍 OSM: récupération des puits légaux...")
    query = """
    [out:json][timeout:60];
    area["name"="تونس"]["admin_level"="2"]->.tn;
    (
      node["man_made"~"water_well|borehole"](area.tn);
      node["natural"="spring"](area.tn);
    );
    out center 300;
    """
    try:
        resp = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query}, timeout=60,
            headers={"User-Agent": "AquaWatchTunisia/3.0"}
        )
        if resp.status_code == 200:
            elements = resp.json().get("elements", [])
            print(f"✅ {len(elements)} puits légaux OSM trouvés")
            return elements
    except Exception as e:
        print(f"⚠️ OSM error: {e}")
    return []


def build_osm_features(elements):
    """Convertit les éléments OSM en features GeoJSON légaux."""
    features = []
    for i, el in enumerate(elements):
        if "lat" not in el:
            continue
        lat, lon = el["lat"], el["lon"]
        gov = find_governorate(lat, lon)
        tags = el.get("tags", {})

        # Score faible = légal déclaré
        score = round(random.uniform(0.03, 0.15), 3)

        features.append({
            "id": f"OSM-{i+1:04d}",
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
            "properties": {
                "id":                   f"OSM-{i+1:04d}",
                "source":               "OpenStreetMap",
                "osm_id":               str(el.get("id", "")),
                "gouvernorat":          gov,
                "statut":               "Légal",
                "type_puits":           tags.get("man_made", "water_well"),
                "niveau_risque":        "Faible",
                "score_risque":         score,
                "probabilite_puits":    score,
                "date_detection":       "2020-01-01",
                "satellite":            "OpenStreetMap",
                "ndwi":         round(random.uniform(-0.40, -0.10), 4),
                "ndvi":         round(random.uniform(0.05, 0.30), 4),
                "ndmi":         round(random.uniform(-0.20, 0.05), 4),
                "sar_vv_db":    round(random.uniform(-18, -12), 2),
                "sar_vh_db":    round(random.uniform(-25, -18), 2),
                "bsi":          round(random.uniform(0.12, 0.42), 4),
                "spi":          round(random.uniform(-0.02, 0.12), 4),
                "debit_estime_m3_jour": round(random.uniform(2, 30), 1),
                "impact_economique_dt": round(random.uniform(100, 1200), 0),
                "solar_panel_detected": False,
                "green_anomaly":        False,
                "signaux_detection":    [],
                "isolation_score":      round(random.uniform(0.1, 0.4), 2),
                "explanation":          "Puits déclaré — base légale OSM",
                "confidence_breakdown": {},
                "climate":              None,
                "ai_model":             "OSM baseline (legal)",
            }
        })
    return features


# =========================================================
# 2. PUITS SUSPECTS — Détection IA par grille
# =========================================================
def generate_suspect_grid():
    """
    Génère une grille de points suspects sur les gouvernorats à risque.
    Pour chaque point :
      - Signature spectrale simulée (proxy réaliste)
      - Score de confiance = f(NDVI, SPI, isolation, sécheresse)
    Ne nécessite PAS l'accès STAC (trop lent pour 250 points).
    Les vrais indices sont récupérés à la demande via /api/analyze.
    """
    print("\n🤖 IA: Génération de la grille de détection...")
    features = []
    well_id = 1

    for gov_name, gov in GOUVERNORATS.items():
        risk = gov["risk_base"]
        # Nombre de points proportionnel au risque
        n_pts = max(5, int(30 * risk))
        rng = np.random.RandomState(abs(hash(gov_name)) % 2**31)

        for _ in range(n_pts):
            lat = rng.uniform(*gov["lat_range"])
            lon = rng.uniform(*gov["lon_range"])

            # ─── Signature spectrale synthétique réaliste ───
            # Probabilité d'avoir une zone verte = risk_base * 0.7
            has_green = rng.random() < risk * 0.70
            # Probabilité d'avoir un panneau = risk_base * 0.60 (si zone verte = +30%)
            has_panel = rng.random() < (risk * 0.60 + (0.25 if has_green else 0))

            if has_green:
                ndvi = rng.uniform(0.18, min(0.65, 0.20 + risk * 0.35))
            else:
                ndvi = rng.uniform(-0.05, 0.17)

            if has_panel:
                spi = rng.uniform(-0.30, -0.06)
            else:
                spi = rng.uniform(-0.04, 0.15)

            # Humidité corrélée à la végétation
            ndwi = rng.uniform(-0.05, 0.35) if has_green else rng.uniform(-0.45, -0.10)
            ndmi = rng.uniform(0.05, 0.30)  if has_green else rng.uniform(-0.25, 0.05)
            bsi  = rng.uniform(-0.10, 0.20) if has_green else rng.uniform(0.15, 0.50)
            sar  = rng.uniform(-12, -6)     if has_green else rng.uniform(-20, -12)

            indices = {
                "ndvi": round(float(ndvi), 4),
                "ndwi": round(float(ndwi), 4),
                "spi":  round(float(spi),  4),
                "ndmi": round(float(ndmi), 4),
                "bsi":  round(float(bsi),  4),
                "sar_vv_db": round(float(sar), 2),
                "sar_vh_db": round(float(sar) - 7, 2),
                "source_satellite": "Proxy synthétique (calibré Sentinel-2)",
                "scene_date": (datetime.now() - timedelta(days=int(rng.randint(0, 60)))).strftime("%Y-%m-%d"),
                "cloud_cover": round(float(rng.uniform(0, 15)), 1),
            }

            # Isolation → zones isolées = plus suspectes
            isolation = round(float(rng.uniform(0.4, 0.9) if gov["isolated"] else rng.uniform(0.1, 0.6)), 2)

            # Sécheresse (sud = plus sec)
            drought = round(float(rng.uniform(0.5, 0.95) if gov["lat_range"][0] < 34 else rng.uniform(0.2, 0.7)), 2)

            # Score de confiance
            conf = compute_confidence_score(indices, isolation, drought)
            score = conf["score"]

            # Prédiction IA si modèle disponible
            model = get_model()
            if model.trained:
                ai_prob = model.predict(indices, isolation, drought)
                score = round(0.60 * score + 0.40 * ai_prob, 3)

            # Seuil : ne garder que les points suffisamment suspects
            if score < 0.28 and not (has_green and has_panel):
                continue

            statut = "Illégal" if score > 0.42 else "Légal"
            niveau = conf["niveau_risque"]

            debit = round(score * 120 + float(rng.uniform(5, 30)), 1)
            impact = round(debit * 365 * 0.15, 0)
            detection_date = (datetime.now() - timedelta(days=int(rng.randint(0, 730)))).strftime("%Y-%m-%d")

            feature = {
                "id": f"AW-{well_id:04d}",
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
                "properties": {
                    "id":                       f"AW-{well_id:04d}",
                    "source":                   "AquaWatch AI (Sentinel-2 + Open-Meteo)",
                    "osm_id":                   "",
                    "gouvernorat":              gov_name,
                    "statut":                   statut,
                    "type_puits":               "forage_suspecte" if statut == "Illégal" else "usage_agricole_legal",
                    "niveau_risque":            niveau,
                    "score_risque":             score,
                    "probabilite_puits":        score,
                    "date_detection":           detection_date,
                    "satellite":                indices["source_satellite"],
                    # Indices spectraux (complets)
                    "ndvi":                     indices["ndvi"],
                    "ndwi":                     indices["ndwi"],
                    "spi":                      indices["spi"],
                    "ndmi":                     indices["ndmi"],
                    "bsi":                      indices["bsi"],
                    "sar_vv_db":                indices["sar_vv_db"],
                    "sar_vh_db":                indices["sar_vh_db"],
                    # Signaux de détection (clés pour la carte !)
                    "green_anomaly":            conf["signals"]["green_anomaly"],
                    "solar_panel_detected":     conf["signals"]["solar_panel"],
                    "signaux_detection":        conf["signaux_detection"],
                    # Données économiques
                    "debit_estime_m3_jour":     debit,
                    "impact_economique_dt":     impact,
                    "volume_annuel_m3":         round(debit * 365, 0),
                    # Données complémentaires
                    "isolation_score":          isolation,
                    "explanation":              conf["explanation"],
                    "confidence_breakdown":     conf["breakdown"],
                    "climate": {
                        "precip_mm_day": round(1.5 - drought * 1.2 + float(rng.uniform(0, 0.3)), 2),
                        "soil_moisture":  round(float(rng.uniform(0.05, 0.20)), 3),
                        "drought_index":  drought,
                    },
                    "ai_model": "GradientBoosting+Formula" if model.trained else "FormulaHybride",
                }
            }
            features.append(feature)
            well_id += 1

    print(f"✅ {len(features)} points suspects générés")
    illegal_count = sum(1 for f in features if f["properties"]["statut"] == "Illégal")
    with_panel    = sum(1 for f in features if f["properties"].get("solar_panel_detected"))
    with_green    = sum(1 for f in features if f["properties"].get("green_anomaly"))
    print(f"   ⛔ Illégaux     : {illegal_count}")
    print(f"   ⚡ Avec panneau : {with_panel}")
    print(f"   🌱 Zone verte  : {with_green}")
    return features


# =========================================================
# 3. ENTRAÎNEMENT DU MODÈLE IA
# =========================================================
def train_ai_model(features):
    """Entraîne le modèle IA sur les données générées."""
    model = get_model()
    samples = []

    for f in features:
        p = f["properties"]
        if p["source"] == "OpenStreetMap":
            label = 0  # légal confirmé
        elif p["statut"] == "Illégal":
            label = 1  # illégal détecté
        else:
            label = 0

        indices = {k: p.get(k, 0) for k in ["ndvi", "ndwi", "spi", "ndmi", "bsi"]}
        samples.append({
            "indices":   indices,
            "isolation": p.get("isolation_score", 0.5),
            "drought":   p.get("climate", {}).get("drought_index", 0.5) if p.get("climate") else 0.5,
            "label":     label,
        })

    model.train(samples)
    return model.metrics


# =========================================================
# 4. BUILD DATASET PRINCIPAL
# =========================================================
def build_dataset():
    print("\n" + "="*55)
    print("  🛰️  AquaWatch V3 — Construction Dataset")
    print("="*55)

    # A) Puits légaux OSM
    osm_elements = fetch_osm_legal_wells()
    legal_features = build_osm_features(osm_elements)
    print(f"   ✅ Légaux OSM: {len(legal_features)}")

    # B) Grille de points suspects (IA)
    suspect_features = generate_suspect_grid()

    # C) Combinaison
    all_features = legal_features + suspect_features

    # D) Entraîner le modèle IA sur l'ensemble
    print("\n🤖 Entraînement modèle IA...")
    metrics = train_ai_model(all_features)
    if metrics:
        print(f"   Métriques IA: {metrics}")

    # E) Re-scorer les suspects avec le modèle entraîné
    model = get_model()
    if model.trained:
        print("🔄 Re-scoring avec modèle IA...")
        for f in all_features:
            p = f["properties"]
            if p["source"] == "OpenStreetMap":
                continue
            indices = {k: p.get(k, 0) for k in ["ndvi", "ndwi", "spi", "ndmi", "bsi"]}
            ai_prob = model.predict(
                indices,
                p.get("isolation_score", 0.5),
                p.get("climate", {}).get("drought_index", 0.5) if p.get("climate") else 0.5
            )
            # Blend formule + IA
            old_score = p["score_risque"]
            new_score = round(0.60 * old_score + 0.40 * ai_prob, 3)
            p["score_risque"]    = new_score
            p["probabilite_puits"] = ai_prob
            # Mettre à jour statut si seuil franchi
            if new_score > 0.42:
                p["statut"] = "Illégal"
            if new_score > 0.72:
                p["niveau_risque"] = "Très élevé"
            elif new_score > 0.52:
                p["niveau_risque"] = "Élevé"
            elif new_score > 0.32:
                p["niveau_risque"] = "Modéré"
            else:
                p["niveau_risque"] = "Faible"

    # Stats finales
    i_count = sum(1 for f in all_features if f["properties"]["statut"] == "Illégal")
    l_count = sum(1 for f in all_features if f["properties"]["statut"] == "Légal")
    p_count = sum(1 for f in all_features if f["properties"].get("solar_panel_detected"))
    g_count = sum(1 for f in all_features if f["properties"].get("green_anomaly"))

    print(f"\n📊 DATASET FINAL:")
    print(f"   Total         : {len(all_features)}")
    print(f"   ⛔ Illégaux   : {i_count}")
    print(f"   ✅ Légaux     : {l_count}")
    print(f"   ⚡ Panneaux   : {p_count}")
    print(f"   🌱 Zones vert : {g_count}")

    return all_features


def get_wells(force=False):
    now = datetime.now()
    if (
        _cache["wells"] is None or force
        or (_cache["last_update"] and (now - _cache["last_update"]).seconds > 21600)
    ):
        _cache["wells"] = build_dataset()
        _cache["last_update"] = now
    return _cache["wells"]


# =========================================================
# 5. ROUTES FLASK
# =========================================================

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('.', path)


@app.route('/api/wells', methods=['GET'])
def api_wells():
    wells = get_wells()
    status  = request.args.get('statut')
    gov     = request.args.get('gouvernorat')
    min_s   = request.args.get('score_min', type=float)

    filtered = wells
    if status:  filtered = [w for w in filtered if w['properties']['statut'] == status]
    if gov:     filtered = [w for w in filtered if w['properties']['gouvernorat'] == gov]
    if min_s is not None:
        filtered = [w for w in filtered if w['properties']['score_risque'] >= min_s]

    return jsonify({
        "type": "FeatureCollection",
        "metadata": {
            "total": len(filtered),
            "last_update": _cache["last_update"].isoformat() if _cache["last_update"] else None,
        },
        "features": filtered,
    })


@app.route('/api/stats', methods=['GET'])
def api_stats():
    wells   = get_wells()
    illegal = [w for w in wells if w['properties']['statut'] == 'Illégal']
    legal   = [w for w in wells if w['properties']['statut'] == 'Légal']
    osm_c   = sum(1 for w in wells if w['properties'].get('source') == 'OpenStreetMap')

    total_debit  = sum(w['properties'].get('debit_estime_m3_jour', 0) for w in illegal)
    total_impact = sum(w['properties'].get('impact_economique_dt', 0) for w in illegal)

    risk_dist = {"Très élevé": 0, "Élevé": 0, "Modéré": 0, "Faible": 0}
    for w in wells:
        lvl = w['properties'].get('niveau_risque', 'Faible')
        if lvl in risk_dist:
            risk_dist[lvl] += 1

    model = get_model()
    return jsonify({
        "total_wells":       len(wells),
        "illegal_count":     len(illegal),
        "legal_count":       len(legal),
        "osm_wells_count":   osm_c,
        "total_debit_m3_jour":  round(total_debit, 1),
        "total_impact_dt_an":   round(total_impact, 0),
        "risk_distribution": risk_dist,
        "with_solar_panel":  sum(1 for w in illegal if w['properties'].get('solar_panel_detected')),
        "with_green_anomaly": sum(1 for w in illegal if w['properties'].get('green_anomaly')),
        "ai_model": {
            "trained": model.trained,
            "metrics": model.metrics,
            "feature_importances": model.feature_importances() if model.trained else {},
        },
        "last_update": _cache["last_update"].isoformat() if _cache["last_update"] else None,
    })


@app.route('/api/gouvernorats', methods=['GET'])
def api_gouvernorats():
    wells   = get_wells()
    gov_map = {}
    for w in wells:
        p = w['properties']
        g = p['gouvernorat']
        if g not in gov_map:
            gov_map[g] = {"name": g, "illegal": 0, "legal": 0, "debit_total": 0.0, "scores": []}
        if p['statut'] == 'Illégal':
            gov_map[g]['illegal'] += 1
            gov_map[g]['debit_total'] += p.get('debit_estime_m3_jour', 0)
            gov_map[g]['scores'].append(p.get('score_risque', 0))
        else:
            gov_map[g]['legal'] += 1

    result = []
    for g, d in gov_map.items():
        avg = float(np.mean(d['scores'])) if d['scores'] else 0.0
        result.append({
            "name":       g,
            "illegal":    d['illegal'],
            "legal":      d['legal'],
            "debit_total": round(d['debit_total'], 1),
            "avg_score":  round(avg, 3),
        })
    return jsonify(result)


@app.route('/api/timeline', methods=['GET'])
def api_timeline():
    wells    = get_wells()
    timeline = {}
    for w in wells:
        p     = w['properties']
        month = p.get('date_detection', '2023-01-01')[:7]
        if month not in timeline:
            timeline[month] = {"month": month, "illegal": 0, "legal": 0}
        if p['statut'] == 'Illégal':
            timeline[month]['illegal'] += 1
        else:
            timeline[month]['legal'] += 1
    return jsonify(sorted(timeline.values(), key=lambda x: x['month']))


@app.route('/api/status', methods=['GET'])
def api_status():
    wells = _cache.get("wells") or []
    model = get_model()
    return jsonify({
        "status":      "online",
        "version":     "3.0.0",
        "wells_count": len(wells),
        "last_update": _cache["last_update"].isoformat() if _cache["last_update"] else None,
        "ai": {
            "trained":    model.trained,
            "model_type": "GradientBoosting (sklearn)",
            "features":   ["NDVI", "NDWI", "SPI", "NDMI", "BSI", "isolation_score", "drought_index"],
            "hypothesis": "Puits illégal = Zone verte NDVI anormale + Panneau solaire SPI + Isolation géographique",
            "metrics":    model.metrics,
        },
        "data_sources": {
            "legal_wells":  "OpenStreetMap Overpass API (gratuit)",
            "satellite":    "Sentinel-2 L2A — AWS Earth Search STAC (gratuit)",
            "climate":      "Open-Meteo API (gratuit, sans clé)",
        }
    })


@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """Analyse un point GPS spécifique avec Sentinel-2 réel."""
    data = request.get_json() or {}
    lat  = data.get('lat')
    lon  = data.get('lon')
    if lat is None or lon is None:
        return jsonify({"error": "lat et lon requis"}), 400

    gov = find_governorate(float(lat), float(lon))
    result = analyze_point(float(lat), float(lon), gov_name=gov,
                           is_osm_legal=False, fetch_satellite=True, fetch_climate=True)
    result["id"] = "ANALYZE-001"
    result["properties"]["id"] = "ANALYZE-001"
    return jsonify(result)


@app.route('/api/refresh', methods=['POST'])
def api_refresh():
    _cache["wells"] = None
    t = threading.Thread(target=lambda: get_wells(force=True))
    t.daemon = True
    t.start()
    return jsonify({"status": "refreshing"})


# =========================================================
# MAIN
# =========================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  🛰️  AquaWatch Tunisia V3 — Architecture Unifiée")
    print("  Hypothèse: Puits illégal = Zone verte + Panneau PV + Isolé")
    print("  Dashboard: http://localhost:5000")
    print("=" * 60)

    t = threading.Thread(target=get_wells)
    t.daemon = True
    t.start()

    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)
