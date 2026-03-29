# EcoWave Tunisia 2.0 — Architecture Robuste

## 🎯 Objectif
Détection scientifique de forages d'eau suspects en Tunisie via analyse multi-critères des données satellites Sentinel-2 et contexte climatique.

---

## 📊 Architecture

### Principes fondamentaux

| Principe | Implémentation |
|----------|---------------|
| **Baseline légale** | Puits OpenStreetMap = déclarés = **LÉGAUX** |
| **Détection** | Analyse multi-critères (pas de "détection de panneau solaire") |
| **Résolution** | Sentinel-2 10m/pixel = parcelles **≥ 100m²** |
| **Validation** | Train/test split réel, métriques calculées |

---

## 🛰️ Méthodologie de Détection

### Score Composite (0-1)

```
Score = 0.35 × NDVI_Anomalie
      + 0.25 × Stress_Hydrique
      + 0.20 × Isolation
      + 0.15 × Tendance
      + 0.05 × Humidité_Sol
```

### Indicateurs

| Indice | Description | Source |
|--------|-------------|--------|
| **NDVI** | Végétation anormale en zone aride | Sentinel-2 B04, B08 |
| **NDWI** | Humidité du sol | Sentinel-2 B03, B08 |
| **Water Stress** | Irrigation suspecte si sécheresse | Open-Meteo API |
| **Isolation** | Distance aux zones habitées | OSM + géométrie |

### Limitations scientifiques

⚠️ **Impossible avec Sentinel-2 (10m/pixel)** :
- Panneaux solaires individuels (~2m²)
- Forages isolés < 100m²

✅ **Détectable** :
- Parcelles irriguées > 100m² (10×10m)
- Tendances temporelles sur 3-6 mois

---

## 🗂️ Structure des fichiers

```
EcoWave/
├── app.py                  # Backend Flask (API REST)
├── index.html              # Frontend Dashboard
├── css/style.css           # Styles
├── js/
│   ├── dashboard.js        # Logique tableau de bord
│   └── map.js              # Carte interactive (réaliste)
├── python/
│   ├── eco_detector.py     # NOUVEAU: Détection scientifique
│   ├── sentinel_detector.py # OLD (backup)
│   └── requirements.txt    # Dépendances
└── data/
    └── wells_detected.geojson # Généré dynamiquement
```

---

## 🔌 API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/wells` | Tous les puits avec filtres |
| `GET /api/stats` | Statistiques globales |
| `POST /api/analyze` | Analyse un point (lat, lon) |
| `GET /api/status` | Statut système + métriques ML |
| `POST /api/refresh` | Rechargement OSM + Sentinel-2 |

---

## 🚀 Démarrage

```bash
# 1. Installation
cd python
pip install -r requirements.txt

# 2. Lancer backend
cd ..
python app.py

# 3. Ouvrir
http://localhost:5000
```

---

## 📈 Métriques de validation

Le modèle ML (Gradient Boosting) est entraîné avec :
- **Train/test split**: 75/25
- **Validation**: Cross-validation 5-fold
- **Métriques**: Accuracy, AUC-ROC, F1-Score

---

## 🎓 Références scientifiques

1. **Sentinel-2 MSI**: 10m/pixel bands B02, B03, B04, B08
2. **NDVI**: (NIR - Red) / (NIR + Red) — Rouse et al. 1973
3. **NDWI**: (Green - NIR) / (Green + NIR) — Gao 1996
4. **Copernicus Programme**: ESA Open Access Hub

---

## ⚠️ Honnêteté scientifique

Ce système ne prétend pas détecter :
- ❌ Panneaux solaires individuels (trop petits)
- ❌ Forages cachés sans irrigation visible
- ❌ Activité nocturne ou souterraine

Mais détecte :
- ✅ Parcelles irriguées anormalement
- ✅ Stress hydrique + verdure (signature pompage)
- ✅ Zones isolées avec activité agricole suspecte

---

**Version**: 2.0.0  
**Méthodologie**: Analyse multi-critères spectrale  
**Résolution**: Sentinel-2 L2A (10m/pixel)
