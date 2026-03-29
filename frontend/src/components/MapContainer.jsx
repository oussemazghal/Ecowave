import React, { useState, useEffect } from 'react';
import { MapContainer, TileLayer, Marker, Popup, Circle } from 'react-leaflet';
import MarkerClusterGroup from 'react-leaflet-cluster';
import L from 'leaflet';
import DOMPurify from 'dompurify';

import 'leaflet/dist/leaflet.css';

delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon-2x.png',
  iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-shadow.png',
});

/* ─── Icônes colorées ─────────────────────────────────────── */
function createWellIcon(feature) {
  const p = feature.properties;
  const isLegal = p.statut === 'Légal';
  const score = p.score_risque || 0;

  let color;
  if (isLegal) color = '#00e676';           // vert vif
  else if (score > 0.75) color = '#ff1744'; // rouge critique
  else if (score > 0.55) color = '#ff6d00'; // orange élevé
  else color = '#ffea00';                   // jaune modéré

  const size = isLegal ? 10 : Math.round(10 + score * 14);
  const glow = !isLegal ? `box-shadow:0 0 10px ${color}99;` : '';

  return L.divIcon({
    html: `<div style="width:${size}px;height:${size}px;background:${color};border:2px solid rgba(255,255,255,0.85);border-radius:50%;${glow}"></div>`,
    className: '',
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
    popupAnchor: [0, -size / 2],
  });
}

function createClusterCustomIcon(cluster) {
  const count = cluster.getChildCount();
  const size = Math.min(52, 28 + count * 0.5);
  return L.divIcon({
    html: `<div style="width:${size}px;height:${size}px;background:rgba(5,10,20,0.88);border:2px solid #ff6d00;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;color:#ff6d00;box-shadow:0 0 12px #ff6d0066;">${count}</div>`,
    className: '',
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
  });
}

/* ─── Codes WMO → description lisible ──────────────────────── */
const WMO_CODES = {
  0:'☀️ Ciel dégagé',1:'🌤️ Principalement dégagé',2:'⛅ Partiellement nuageux',3:'☁️ Couvert',
  45:'🌫️ Brouillard',48:'🌫️ Brouillard givrant',51:'🌦️ Bruine légère',53:'🌦️ Bruine modérée',
  55:'🌧️ Bruine dense',61:'🌧️ Pluie légère',63:'🌧️ Pluie modérée',65:'🌧️ Pluie forte',
  71:'🌨️ Neige légère',73:'🌨️ Neige modérée',75:'❄️ Neige forte',80:'🌦️ Averses légères',
  95:'⛈️ Orage',96:'⛈️ Orage avec grêle',
};

/* ─── Popup individuel avec fetch météo ─────────────────────── */
function WellPopup({ f, solarAnalysis, testSolar, loadingSolar }) {
  const [lng, lat] = f.geometry.coordinates;
  const p = f.properties;
  const isLegal = p.statut === 'Légal';
  const score = p.score_risque || 0;
  const color = isLegal ? '#00c853' : (score > 0.7 ? '#ff1744' : '#ff6d00');

  const [weather, setWeather] = useState(null);
  const [city, setCity] = useState(p.gouvernorat || '—');
  const [loadingW, setLoadingW] = useState(true);

  /* Reverse geocoding gratuit via OpenStreetMap Nominatim */
  useEffect(() => {
    fetch(`https://nominatim.openstreetmap.org/reverse?lat=${lat}&lon=${lng}&format=json`)
      .then(r => r.json())
      .then(d => {
        const a = d.address || {};
        const name = a.city || a.town || a.village || a.county || p.gouvernorat;
        setCity(name);
      })
      .catch(() => {});
  }, [lat, lng]);

  /* Météo multi-variables via Open-Meteo (gratuit & sans clé) */
  useEffect(() => {
    const params = new URLSearchParams({
      latitude: lat, longitude: lng,
      current: 'temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weathercode,windspeed_10m,winddirection_10m,surface_pressure,uv_index',
      timezone: 'Africa/Tunis',
    });
    fetch(`https://api.open-meteo.com/v1/forecast?${params}`)
      .then(r => r.json())
      .then(d => { setWeather(d.current); setLoadingW(false); })
      .catch(() => setLoadingW(false));
  }, [lat, lng]);

  const windDegToDir = (deg) => {
    const dirs = ['N','NE','E','SE','S','SO','O','NO'];
    return dirs[Math.round(deg / 45) % 8];
  };

  return (
    <div style={{ fontFamily: 'Inter,sans-serif', minWidth: 250, maxWidth: 300, color: '#111', fontSize: 13 }}>
      {/* ── En-tête ── */}
      <div style={{ background: color, color: '#fff', padding: '8px 12px', borderRadius: '6px 6px 0 0', fontWeight: 800, fontSize: 15 }}>
        {isLegal ? '✅' : '⚠️'}&nbsp;{city}
      </div>

      <div style={{ padding: '10px 12px', background: '#fff', border: `2px solid ${color}`, borderTop: 'none', borderRadius: '0 0 6px 6px' }}>
        {/* ── Score de présence / risque ── */}
        <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
          <div style={{ flex: 1, background: '#f5f5f5', borderRadius: 6, padding: '6px 10px', textAlign: 'center' }}>
            <div style={{ fontSize: 11, color: '#666' }}>Statut</div>
            <div style={{ fontWeight: 700, color }}>{p.statut}</div>
          </div>
          <div style={{ flex: 1, background: '#f5f5f5', borderRadius: 6, padding: '6px 10px', textAlign: 'center' }}>
            <div style={{ fontSize: 11, color: '#666' }}>Score risque</div>
            <div style={{ fontWeight: 800, fontSize: 18, color }}>{Math.round(score * 100)}%</div>
          </div>
          <div style={{ flex: 1, background: '#f5f5f5', borderRadius: 6, padding: '6px 10px', textAlign: 'center' }}>
            <div style={{ fontSize: 11, color: '#666' }}>Confiance</div>
            <div style={{ fontWeight: 700, color: '#333' }}>{Math.round((p.confidence || 0) * 100)}%</div>
          </div>
        </div>

        {/* ── Score de présence (puits détecté ou pas) ── */}
        <div style={{ background: isLegal ? '#e8f5e9' : '#fff3e0', borderRadius: 6, padding: '6px 10px', marginBottom: 8, fontSize: 12 }}>
          <strong>🔍 Présence estimée :</strong>&nbsp;
          {isLegal
            ? `✔️ Puits déclaré OSM (${Math.round((p.confidence || 0.95) * 100)}% de certitude)`
            : `⚠️ ${score > 0.7 ? 'Très probablement illégal' : 'Suspicion modérée'} — Score IA: ${Math.round(score * 100)}%`}
        </div>

        {/* ── Coordonnées & ID ── */}
        <div style={{ fontSize: 11, color: '#888', marginBottom: 8 }}>
          📌 {lat.toFixed(4)}, {lng.toFixed(4)} &nbsp;|&nbsp; ID: {p.id?.substring(0,10)}
          <br/>📡 Source: {p.source}
        </div>

        {/* ── Météo ── */}
        <div style={{ borderTop: '1px solid #eee', paddingTop: 8, marginBottom: 8 }}>
          <div style={{ fontWeight: 700, marginBottom: 4 }}>🌤️ Météo en temps réel</div>
          {loadingW ? (
            <div style={{ color: '#aaa', fontSize: 12 }}>Chargement météo...</div>
          ) : weather ? (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4, fontSize: 12 }}>
              <div>🌡️ Temp: <strong>{weather.temperature_2m}°C</strong></div>
              <div>🤔 Ressenti: <strong>{weather.apparent_temperature}°C</strong></div>
              <div>💧 Humidité: <strong>{weather.relative_humidity_2m}%</strong></div>
              <div>🌧️ Précipit.: <strong>{weather.precipitation} mm</strong></div>
              <div>💨 Vent: <strong>{weather.windspeed_10m} km/h {windDegToDir(weather.winddirection_10m)}</strong></div>
              <div>📊 Pression: <strong>{Math.round(weather.surface_pressure)} hPa</strong></div>
              <div>☀️ UV: <strong>{weather.uv_index}</strong></div>
              <div style={{ gridColumn: '1/-1' }}>{WMO_CODES[weather.weathercode] || '—'}</div>
            </div>
          ) : (
            <div style={{ color: '#aaa', fontSize: 12 }}>Météo indisponible</div>
          )}
        </div>

        {/* ── Scanner Solaire (puits suspects uniquement) ── */}
        {!isLegal && (
          <div style={{ borderTop: '1px solid #eee', paddingTop: 8 }}>
            {solarAnalysis[p.id] ? (
              <div style={{ fontSize: 12, background: solarAnalysis[p.id].solar_detected ? '#fff8e1' : '#e8f5e9', padding: 8, borderRadius: 4 }}>
                <strong>{solarAnalysis[p.id].solar_detected ? '⚠️ Panneau(x) détecté(s)' : '✅ Aucun panneau'}</strong>
                <br/><span style={{fontSize:11}}>{solarAnalysis[p.id].message}</span>
                {solarAnalysis[p.id].hybrid_score !== undefined && (
                  <div style={{marginTop:4, fontWeight:700, color: '#e65100'}}>
                    Score hybride IA: {Math.round(solarAnalysis[p.id].hybrid_score * 100)}%
                  </div>
                )}
              </div>
            ) : (
              <button
                onClick={() => testSolar(p.id, lat, lng)}
                style={{ background: '#0d1b2a', color: '#00d4ff', border: '1px solid #00d4ff', borderRadius: 4, padding: '7px 12px', width: '100%', cursor: 'pointer', fontSize: 12, fontWeight: 600 }}
              >
                {loadingSolar === p.id ? '⏳ Analyse YOLOv5 en cours...' : '🛰️ Scanner Panneaux Solaires (IA)'}
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

/* ─── Composant principal EcoMap ───────────────────────────── */
export default function EcoMap({ apiBase }) {
  const [wells, setWells] = useState([]);
  const [stats, setStats] = useState({ total: 0, legal: 0, suspect: 0, highRisk: 0, mediumRisk: 0 });
  const [solarAnalysis, setSolarAnalysis] = useState({});
  const [loadingSolar, setLoadingSolar] = useState(null);
  const [selectedCity, setSelectedCity] = useState("Tous");
  const [mapLayer, setMapLayer] = useState("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}");

  const testSolar = async (id, lat, lon) => {
    setLoadingSolar(id);
    try {
      const res = await fetch(`${apiBase}/api/solar`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ lat, lon }),
      });
      const data = await res.json();
      setSolarAnalysis(prev => ({ ...prev, [id]: data }));
    } catch (e) { console.error(e); }
    setLoadingSolar(null);
  };

  useEffect(() => {
    let interval;

    const fetchWells = async () => {
      try {
        const res = await fetch(`${apiBase}/api/wells`);
        const data = await res.json();
        const features = data.features || [];

        if (features.length > 0) {
          setWells(features);
          const s = features.reduce((acc, f) => {
            const p = f.properties;
            acc.total++;
            if (p.statut === 'Légal') acc.legal++;
            else {
              acc.suspect++;
              if (p.score_risque > 0.70) acc.highRisk++;
              else if (p.score_risque > 0.35) acc.mediumRisk++;
            }
            return acc;
          }, { total: 0, legal: 0, suspect: 0, highRisk: 0, mediumRisk: 0 });
          setStats(s);
          // Données reçues → arrêt du polling
          clearInterval(interval);
        }
      } catch (err) {
        console.error('Map wells fetch error:', err);
      }
    };

    // Premier appel immédiat
    fetchWells();
    // Retry toutes les 5s si les données ne sont pas encore prêtes
    interval = setInterval(fetchWells, 5000);

    return () => clearInterval(interval);
  }, [apiBase]);

  const allCities = [...new Set(wells.map(f => f.properties.gouvernorat))].sort();
  const displayedWells = wells.filter(f => selectedCity === "Tous" || f.properties.gouvernorat === selectedCity);

  const dispStats = displayedWells.reduce((acc, f) => {
    const p = f.properties;
    acc.total++;
    if (p.statut === 'Légal') acc.legal++;
    else {
      acc.suspect++;
      if (p.score_risque > 0.70) acc.highRisk++;
      else if (p.score_risque > 0.35) acc.mediumRisk++;
    }
    return acc;
  }, { total: 0, legal: 0, suspect: 0, highRisk: 0, mediumRisk: 0 });

  return (
    <section className="section active" id="section-map" style={{ display: 'block' }}>
      <div className="map-layout" style={{ height: 'calc(100vh - 64px)' }}>

        {/* ── Sidebar ── */}
        <div className="map-sidebar" id="map-sidebar">
          <div className="sidebar-header"><h3>Filtres &amp; Contrôles</h3></div>
          
          {/* Nouveau filtre de ville */}
          <div style={{ marginBottom: '15px', padding: '0 10px' }}>
            <label style={{ display: 'block', fontSize: '11px', color: '#4a6d8a', marginBottom: '5px', fontWeight: 600 }}>GOUVERNORAT</label>
            <select 
              value={selectedCity} 
              onChange={(e) => setSelectedCity(e.target.value)}
              style={{ width: '100%', padding: '6px', background: '#0a1523', color: '#fff', border: '1px solid rgba(0,212,255,0.3)', borderRadius: '4px', fontSize: '13px', outline: 'none' }}
            >
              <option value="Tous">Toute la Tunisie</option>
              {allCities.map(c => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>

          {/* Nouveau filtre de calque carte */}
          <div style={{ marginBottom: '20px', padding: '0 10px' }}>
            <label style={{ display: 'block', fontSize: '11px', color: '#4a6d8a', marginBottom: '5px', fontWeight: 600 }}>FOND DE CARTE</label>
            <select 
              value={mapLayer} 
              onChange={(e) => setMapLayer(e.target.value)}
              style={{ width: '100%', padding: '6px', background: '#0a1523', color: '#fff', border: '1px solid rgba(0,212,255,0.3)', borderRadius: '4px', fontSize: '13px', outline: 'none' }}
            >
              <option value="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}">Satellite (Esri)</option>
              <option value="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png">Plan (OSM)</option>
              <option value="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png">Sombre (CartoDB)</option>
            </select>
          </div>

          <div className="sidebar-stats">
            <div className="stat-row"><span>Puits affichés</span><span className="stat-val">{dispStats.total}</span></div>
            <div className="stat-row"><span>🟢 Légaux (OSM)</span><span className="stat-val" style={{color:'#00e676'}}>{dispStats.legal}</span></div>
            <div className="stat-row"><span>🔴 Illégaux / Suspects</span><span className="stat-val red">{dispStats.suspect}</span></div>
            <div className="stat-row"><span>⛔ Hauts Risques (&gt; 70%)</span><span className="stat-val red">{dispStats.highRisk}</span></div>
            <div className="stat-row"><span>🟠 Risque Moyen</span><span className="stat-val" style={{color:'#ff6d00'}}>{dispStats.mediumRisk}</span></div>
          </div>

          {/* Légende */}
          <div style={{marginTop: 20, padding: '10px 14px', borderTop: '1px solid rgba(0,212,255,0.15)'}}>
            <div style={{fontSize: 11, color: '#4a6d8a', marginBottom: 8, fontWeight: 600}}>LÉGENDE</div>
            {[
              { color: '#00e676', label: 'Légal (déclaré OSM)' },
              { color: '#ff1744', label: 'Illégal critique (>75%)' },
              { color: '#ff6d00', label: 'Suspect élevé (>55%)' },
              { color: '#ffea00', label: 'Modéré (<55%)' },
            ].map(({ color, label }) => (
              <div key={color} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 5 }}>
                <div style={{ width: 12, height: 12, borderRadius: '50%', background: color, flexShrink: 0 }}/>
                <span style={{ fontSize: 11, color: '#8aadcc' }}>{label}</span>
              </div>
            ))}
          </div>
        </div>

        {/* ── Carte ── */}
        <div className="map-container" style={{ flex: 1, position: 'relative' }}>
          <MapContainer center={[34.0, 9.5]} zoom={7} style={{ height: '100%', width: '100%', background: '#020810' }}>
            <TileLayer
              attribution='EcoWave & contributors'
              url={mapLayer}
            />
            <MarkerClusterGroup iconCreateFunction={createClusterCustomIcon} maxClusterRadius={50} disableClusteringAtZoom={13}>
              {displayedWells.map((f, i) => {
                const [lng, lat] = f.geometry.coordinates;
                const p = f.properties;
                const isLegal = p.statut === 'Légal';
                const color = isLegal ? '#00e676' : (p.score_risque > 0.7 ? '#ff1744' : '#ff6d00');

                return (
                  <Marker key={i} position={[lat, lng]} icon={createWellIcon(f)}>
                    <Popup className="eco-popup" minWidth={260}>
                      <WellPopup f={f} solarAnalysis={solarAnalysis} testSolar={testSolar} loadingSolar={loadingSolar} />
                    </Popup>
                    {!isLegal && p.score_risque > 0.5 && (
                      <Circle
                        center={[lat, lng]}
                        pathOptions={{ color, fillColor: color, fillOpacity: 0.12, opacity: 0.45 }}
                        radius={60 + p.score_risque * 60}
                      />
                    )}
                  </Marker>
                );
              })}
            </MarkerClusterGroup>
          </MapContainer>
        </div>
      </div>
    </section>
  );
}
