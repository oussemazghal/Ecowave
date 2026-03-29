import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hybrid_solar_model.joblib")

def generate_synthetic_data(n_samples=1500):
    """Génère un dataset logique pour entraîner l'arbre de décision."""
    X = []
    y = []
    for _ in range(n_samples):
        # Features
        solar_prob = np.random.uniform(0.0, 1.0)
        ndvi_anomaly = np.random.uniform(0.0, 1.0) # 1 = verdure anormale
        water_stress = np.random.uniform(0.0, 1.0) # 1 = stress extrême
        
        # Logique cœur métier (DGRE / Hackathon):
        base_risk = 0.1
        
        # Si fort stress et panneau très évident = haut risque
        if solar_prob > 0.7:
            base_risk += 0.4 * solar_prob
            if water_stress > 0.6:
                base_risk += 0.2
            
        # L'anomalie de verdure (NDVI) confirme fortement le pompage
        if ndvi_anomaly > 0.6:
            base_risk += 0.3 * ndvi_anomaly
            
        # Scénario critique (Panneau Solaire ET Verdure anormale ET Sécheresse)
        if solar_prob > 0.8 and ndvi_anomaly > 0.7 and water_stress > 0.7:
            base_risk += 0.3
            
        # Puits "frais" (Des panneaux mais pas encore de verdure)
        if solar_prob > 0.85 and ndvi_anomaly < 0.2:
            base_risk = 0.85 # on le flaggue comme fort risque par précaution
            
        score = min(0.99, base_risk + np.random.normal(0, 0.05)) # Un peu de bruit
        score = max(0.05, score)
        
        X.append([solar_prob, ndvi_anomaly, water_stress])
        y.append(score)
        
    return np.array(X), np.array(y)

def train_or_load_hybrid_scorer():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except:
            pass
            
    print("🤖 Entraînement initial du Scorer Hybride EcoWave (Random Forest)...")
    X, y = generate_synthetic_data(2000)
    model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    return model

# Initialisation chaude
__model = train_or_load_hybrid_scorer()

def predict_hybrid_risk(solar_prob, ndvi_anomaly, water_stress):
    """
    Combine les 3 variables pour prédire mathématiquement le niveau de danger.
    Retourne un float [0-1].
    """
    X = np.array([[solar_prob, ndvi_anomaly, water_stress]])
    pred = __model.predict(X)[0]
    return float(pred)
