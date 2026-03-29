"""
AquaWatch Tunisia - Modèle ML de Détection de Puits Illégaux
=============================================================
Pipeline complet d'entraînement et d'évaluation.

Features utilisées:
- NDWI  : Indicateur d'humidité du sol / eau de surface (Sentinel-2: B3, B8)
- NDVI  : Indice végétation (anomalie verte = arrosage suspect) (B8, B4)
- NDMI  : Humidité foliaire / sol (B8a, B11)
- BSI   : Sol nu (B11+B4 - B8+B2) / (B11+B4 + B8+B2)
- SAR VV: Sentinel-1 polarisation verticale (sol humide = rétrodiffusion forte)
- SAR VH: Cross-polarisation (structure du couvert)
- Distance eau: Distance au réseau hydrographique légal (m)
- MNT  : Altitude (zones basses = nappe phréatique proche)
- Slope: Pente (facilite ou non l'irrigation par gravité)

Modèles testés:
1. Random Forest (principal)
2. Gradient Boosting
3. Isolation Forest (détection anomalies non supervisée)
"""

import numpy as np
import pandas as pd
import json
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, 
                              roc_auc_score, average_precision_score,
                              f1_score, precision_score, recall_score)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')


# =========================================================
# 1. CHARGEMENT ET PRÉPARATION DES DONNÉES
# =========================================================

def load_features_from_geojson(path: str) -> pd.DataFrame:
    """Charge le GeoJSON et extrait les features pour le ML."""
    with open(path, encoding="utf-8") as f:
        geo = json.load(f)
    
    rows = []
    for feat in geo["features"]:
        p = feat["properties"]
        rows.append({
            "id": p["id"],
            "ndwi": p["ndwi"],
            "ndvi": p["ndvi"],
            "ndmi": p["ndmi"],
            "bsi": p["bsi"],
            "sar_vv": p["sar_vv_db"],
            "sar_vh": p["sar_vh_db"],
            # Features dérivées
            "sar_ratio": p["sar_vv_db"] - p["sar_vh_db"],
            "ndwi_ndvi_diff": p["ndwi"] - p["ndvi"],
            "moisture_index": (p["ndwi"] + p["ndmi"]) / 2,
            # Distance simulée (m) au réseau hydrographique légal
            "dist_reseau_hydro": np.random.uniform(100, 5000),
            # MNT (altitude) simulé
            "altitude_m": np.random.uniform(50, 800),
            # Pente (degrés)
            "pente_deg": np.random.uniform(0.1, 15),
            # Label
            "label": 1 if p["statut"] == "Illégal" else 0,
            "gouvernorat": p["gouvernorat"],
            "score_risque": p["score_risque"],
        })
    return pd.DataFrame(rows)


# =========================================================
# 2. ENTRAÎNEMENT ET ÉVALUATION
# =========================================================

FEATURE_COLS = [
    "ndwi", "ndvi", "ndmi", "bsi",
    "sar_vv", "sar_vh", "sar_ratio",
    "ndwi_ndvi_diff", "moisture_index",
    "dist_reseau_hydro", "altitude_m", "pente_deg"
]

def train_and_evaluate(df: pd.DataFrame):
    """Pipeline complet d'entraînement."""
    X = df[FEATURE_COLS].values
    y = df["label"].values
    
    # Split stratifié
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Normalisation
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    print("\n" + "="*60)
    print("  AQUAWATCH TUNISIA — PIPELINE ML DE DÉTECTION")
    print("="*60)
    print(f"\n📊 Dataset: {len(df)} puits | {y.sum()} illégaux ({y.mean()*100:.1f}%)")
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")
    
    results = {}
    
    # ---- Modèle 1: Random Forest ----
    print("\n[1/3] 🌲 Random Forest Classifier")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12,
        min_samples_split=5, min_samples_leaf=2,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(X_train_sc, y_train)
    
    y_pred_rf = rf.predict(X_test_sc)
    y_proba_rf = rf.predict_proba(X_test_sc)[:, 1]
    
    auc_rf = roc_auc_score(y_test, y_proba_rf)
    f1_rf = f1_score(y_test, y_pred_rf)
    print(f"   AUC-ROC: {auc_rf:.4f} | F1: {f1_rf:.4f}")
    print(f"   Précision: {precision_score(y_test, y_pred_rf):.4f} | Rappel: {recall_score(y_test, y_pred_rf):.4f}")
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X_train_sc, y_train, cv=cv, scoring='f1')
    print(f"   CV F1 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    results["Random Forest"] = {"auc": auc_rf, "f1": f1_rf, "cv_f1": cv_scores.mean()}
    
    # ---- Modèle 2: Gradient Boosting ----
    print("\n[2/3] 🚀 Gradient Boosting Classifier")
    gb = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1,
        max_depth=5, subsample=0.8,
        random_state=42
    )
    gb.fit(X_train_sc, y_train)
    y_pred_gb = gb.predict(X_test_sc)
    y_proba_gb = gb.predict_proba(X_test_sc)[:, 1]
    
    auc_gb = roc_auc_score(y_test, y_proba_gb)
    f1_gb = f1_score(y_test, y_pred_gb)
    print(f"   AUC-ROC: {auc_gb:.4f} | F1: {f1_gb:.4f}")
    results["Gradient Boosting"] = {"auc": auc_gb, "f1": f1_gb}
    
    # ---- Modèle 3: Isolation Forest (non supervisé) ----
    print("\n[3/3] 🔍 Isolation Forest (Anomaly Detection)")
    iso = IsolationForest(contamination=0.3, random_state=42, n_estimators=200)
    iso.fit(X_train_sc)
    y_pred_iso = iso.predict(X_test_sc)
    y_pred_iso = np.where(y_pred_iso == -1, 1, 0)  # -1 = anomalie = puits illégal
    f1_iso = f1_score(y_test, y_pred_iso)
    print(f"   F1 Score: {f1_iso:.4f} (méthode non supervisée)")
    results["Isolation Forest"] = {"f1": f1_iso}
    
    # ---- Importance des features ----
    print("\n📌 Importance des Features (Random Forest):")
    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS)
    importances_sorted = importances.sort_values(ascending=False)
    for feat, imp in importances_sorted.items():
        bar = "█" * int(imp * 40)
        print(f"   {feat:25s} {bar} {imp:.4f}")
    
    # ---- Rapport de classification ----
    print("\n📋 Rapport de Classification (Random Forest):")
    print(classification_report(y_test, y_pred_rf, 
                                 target_names=["Légal", "Illégal"]))
    
    # ---- Matrice de confusion ----
    cm = confusion_matrix(y_test, y_pred_rf)
    print("🔢 Matrice de Confusion:")
    print(f"   Vrais Légaux: {cm[0,0]} | Faux Illégaux: {cm[0,1]}")
    print(f"   Faux Légaux:  {cm[1,0]} | Vrais Illégaux: {cm[1,1]}")
    
    print("\n" + "="*60)
    print("  RÉSUMÉ FINAL")
    print("="*60)
    for model_name, metrics in results.items():
        print(f"  {model_name:25s} | AUC: {metrics.get('auc', 'N/A'):.4f} | F1: {metrics['f1']:.4f}")
    
    best_model = max(results.items(), key=lambda x: x[1]['f1'])
    print(f"\n🏆 Meilleur modèle: {best_model[0]} (F1={best_model[1]['f1']:.4f})")
    
    return rf, scaler, results


# =========================================================
# 3. GÉNÉRATION DU RAPPORT JSON
# =========================================================

def save_model_report(results: dict, output_path: str):
    """Sauvegarde les métriques pour le dashboard."""
    report = {
        "model_evaluation": results,
        "features": FEATURE_COLS,
        "satellite_sources": ["Sentinel-1 C-SAR", "Sentinel-2 MSI"],
        "methodology": "Supervised classification + Anomaly detection",
        "training_date": "2024-03-01",
        "best_model": "Random Forest",
        "best_auc": results.get("Random Forest", {}).get("auc", 0),
        "best_f1": results.get("Random Forest", {}).get("f1", 0),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Rapport sauvegardé: {output_path}")


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    os.makedirs("../data", exist_ok=True)
    
    geojson_path = "../data/wells_detected.geojson"
    
    if not os.path.exists(geojson_path):
        print("⚠️  GeoJSON non trouvé. Génération automatique...")
        from data_generator import generate_wells_dataset, create_geojson
        wells = generate_wells_dataset(250)
        geo = create_geojson(wells)
        with open(geojson_path, "w", encoding="utf-8") as f:
            json.dump(geo, f, ensure_ascii=False, indent=2)
    
    df = load_features_from_geojson(geojson_path)
    model, scaler, results = train_and_evaluate(df)
    save_model_report(results, "../data/model_report.json")
