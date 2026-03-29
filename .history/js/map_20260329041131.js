/* =========================================================
   AquaWatch Tunisia — Interactive Map with Leaflet
   (Backend API Mode — données réelles OSM + Open-Meteo)
   ========================================================= */

const MAP_API_BASE = window.location.port === '5000' ? '' : 'http://localhost:5000';

// ---- Map State ----
let map = null;
let markerClusterGroup = null;
let aiOverlayLayer = null; // Couche dédiée : zones vertes + panneaux solaires IA
let heatLayer = null;
let allMarkers = [];
let allFeatures = [];
let showHeatmap = false;
let showMarkersMode = true;
let statusFilter = new Set(['Légal']);
let mapInitialized = false;

// ---- Map Tile Layers ----
const TILE_LAYERS = {
  satellite: L.tileLayer(
    'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    { attribution: 'Esri World Imagery | AquaWatch Tunisia', maxNativeZoom: 18, maxZoom: 23 }
  ),
  topo: L.tileLayer(
    'https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',
    { attribution: 'OpenTopoMap | AquaWatch Tunisia', maxNativeZoom: 17, maxZoom: 23 }
  ),
  street: L.tileLayer(
    'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    { attribution: 'CartoDB Dark | AquaWatch Tunisia', maxNativeZoom: 19, maxZoom: 23 }
  ),
};
let currentTileLayer = TILE_LAYERS.satellite;

// =========================================================
// INIT MAP
// =========================================================
window.initMapOnce = function () {
  if (mapInitialized) return;
  mapInitialized = true;

  // Center on Tunisia
  map = L.map('map', {
    center: [33.8, 9.5],
    zoom: 7,
    maxZoom: 23,
    zoomControl: true,
    preferCanvas: true,
  });

  currentTileLayer.addTo(map);

  // Dark overlay for satellite
  const darkOverlay = L.tileLayer(
    'https://{s}.basemaps.cartocdn.com/dark_only_labels/{z}/{x}/{y}{r}.png',
    { opacity: 0.5, maxNativeZoom: 19, maxZoom: 23 }
  );
  darkOverlay.addTo(map);

  // Init cluster group
  markerClusterGroup = L.markerClusterGroup({
    maxClusterRadius: 60,
    showCoverageOnHover: false,
    iconCreateFunction: createClusterIcon,
    disableClusteringAtZoom: 13,
  });

  // Couche IA overlays (indépendante des clusters, toujours visible au zoom)
  aiOverlayLayer = L.layerGroup();
  aiOverlayLayer.addTo(map);

  // Force AI overlays to stay on top
  map.on('zoomend', function () {
    if (aiOverlayLayer) aiOverlayLayer.bringToFront();
  });

  // Show loading indicator
  showMapLoading(true);

  // Fetch from API
  fetchAndRenderWells().then(() => {
    showMapLoading(false);
    map.fitBounds([[30.0, 7.5], [37.6, 11.6]]);
  });

  // Zoom to Tunisia bounds
  map.fitBounds([[30.0, 7.5], [37.6, 11.6]]);
};

// =========================================================
// CLUSTER ICON
// =========================================================
function createClusterIcon(cluster) {
  const markers = cluster.getAllChildMarkers();
  const illegalCount = markers.filter(m => m.options.wellStatus === 'Illégal').length;
  const total = markers.length;
  const ratio = illegalCount / total;

  let color = ratio > 0.75 ? '#ff2244' : ratio > 0.5 ? '#ff8800' : '#ffcc00';
  const size = Math.min(50, 32 + total * 0.5);

  return L.divIcon({
    html: `
      <div style="
        width: ${size}px; height: ${size}px;
        background: rgba(5,10,20,0.85);
        border: 2px solid ${color};
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-family: 'Space Mono', monospace;
        font-size: ${size > 40 ? 13 : 11}px;
        font-weight: 700;
        color: ${color};
        box-shadow: 0 0 12px ${color}66;
      ">${total}</div>`,
    className: '',
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
  });
}

// =========================================================
// CUSTOM MARKER ICON
// =========================================================
function createWellIcon(feature) {
  const p = feature.properties;
  const riskColors = {
    'Très élevé': '#ff2244',
    'Élevé': '#ff8800',
    'Modéré': '#ffcc00',
    'Faible': '#00e676',
  };
  const color = p.statut === 'Légal' ? '#4488ff' : (riskColors[p.niveau_risque] || '#ff8800');
  const isIllegal = p.statut === 'Illégal';
  const size = isIllegal ? 16 : 12;
  const glow = isIllegal ? `box-shadow: 0 0 10px ${color}99;` : '';

  return L.divIcon({
    html: `
      <div style="
        width: ${size}px; height: ${size}px;
        background: ${color};
        border: 2px solid rgba(255,255,255,0.6);
        border-radius: 50%;
        ${glow}
        transition: all 0.2s;
      "></div>`,
    className: '',
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
    popupAnchor: [0, -size / 2],
  });
}

// =========================================================
// RENDER MARKERS
// =========================================================
function renderMarkers(features) {
  if (!map) return;

  markerClusterGroup.clearLayers();
  if (aiOverlayLayer) aiOverlayLayer.clearLayers(); // Nettoyer aussi les overlays IA
  allMarkers = [];

  features.forEach(feature => {
    const [lng, lat] = feature.geometry.coordinates;
    const p = feature.properties;

    const marker = L.marker([lat, lng], {
      icon: createWellIcon(feature),
      wellStatus: p.statut,
      wellRisk: p.niveau_risque,
    });

    // Popup
    marker.bindPopup(createPopupContent(feature), {
      maxWidth: 300,
      className: 'aquawatch-popup',
    });

    // Click → modal
    marker.on('click', () => openWellModal(feature));

    allMarkers.push(marker);
    markerClusterGroup.addLayer(marker);

    // ─── OVERLAYS IA (couche séparée, toujours visibles quel que soit le zoom) ───
    if (p.statut === 'Illégal' && aiOverlayLayer) {
      // 🌱 Zone verte — cercle de 15m autour du puits (PLUS PROCHE du panneau)
      if (p.green_anomaly) {
        L.circle([lat, lng], {
          color: '#00ff88',
          fillColor: '#00ff88',
          fillOpacity: 0.25,
          weight: 3,
          opacity: 0.9,
          radius: 15,  // REDUIT de 40m à 15m pour être proche du panneau
          interactive: true,
        })
          .bindPopup(
            `<div style="font-family:'Inter',sans-serif;color:#e8f4ff">
            <div style="font-size:14px;font-weight:700;color:#00ff88;margin-bottom:6px">🌱 Zone Verte Anormale</div>
            <div style="font-size:12px;color:#8aadcc">NDVI = <strong style="color:#00ff88">${(p.ndvi || 0).toFixed(3)}</strong></div>
            <div style="font-size:11px;color:#4a6d8a;margin-top:4px">Végétation isolée en zone aride — probable irrigation souterraine illégale</div>
          </div>`,
            { maxWidth: 220 }
          )
          .addTo(aiOverlayLayer);
      }

      // ⚡ Panneau solaire — rectangle à 12m au NE du puits (PLUS PROCHE)
      if (p.solar_panel_detected) {
        // Conversion degrés ≈ mètres : 1° lat ≈ 111km, 1° lon ≈ 111km × cos(lat)
        const offsetMeters = 12; // REDUIT de 15m à 12m
        const dLat = offsetMeters / 111000;
        const dLon = offsetMeters / (111000 * Math.cos(lat * Math.PI / 180));

        // Panneau plus grand et visible (8×6m au lieu de 6×4m)
        const panelWidth = dLat * 0.5;  // ~8m
        const panelHeight = dLon * 0.4; // ~6m

        const panelBounds = [
          [lat + dLat, lng + dLon],                    // coin NE
          [lat + dLat - panelWidth, lng + dLon + panelHeight]  // coin SW
        ];

        const panelRect = L.rectangle(panelBounds, {
          color: '#00d4ff',
          fillColor: '#00d4ff',
          fillOpacity: 0.6,  // PLUS VISIBLE
          weight: 3,         // BORDURE PLUS EPAISSE
          opacity: 1,
          interactive: true,
        })
          .bindPopup(
            `<div style="font-family:'Inter',sans-serif;color:#e8f4ff">
            <div style="font-size:14px;font-weight:700;color:#00d4ff;margin-bottom:6px">⚡ Panneau Solaire Détecté</div>
            <div style="font-size:12px;color:#8aadcc">SPI = <strong style="color:#00d4ff">${(p.spi || 0).toFixed(3)}</strong></div>
            <div style="font-size:11px;color:#4a6d8a;margin-top:4px">Reflectance NIR/Bleu basse typique du silicium photovoltaïque — probablement utilisé pour motoriser la pompe</div>
          </div>`,
            { maxWidth: 240 }
          )
          .addTo(aiOverlayLayer);

        // Ligne de connexion entre le puits et le panneau (visuel)
        const lineCoords = [
          [lat, lng],
          [lat + dLat - panelWidth / 2, lng + dLon + panelHeight / 2]
        ];
        L.polyline(lineCoords, {
          color: '#00d4ff',
          weight: 2,
          opacity: 0.6,
          dashArray: '5, 5'
        }).addTo(aiOverlayLayer);
      }

      // Ligne entre zone verte et panneau si les deux présents
      if (p.green_anomaly && p.solar_panel_detected) {
        const offsetMeters = 12;
        const dLat = offsetMeters / 111000;
        const dLon = offsetMeters / (111000 * Math.cos(lat * Math.PI / 180));
        const panelWidth = dLat * 0.5;
        const panelHeight = dLon * 0.4;

        const lineCoords = [
          [lat, lng],  // centre puits
          [lat + dLat - panelWidth / 2, lng + dLon + panelHeight / 2]  // centre panneau
        ];

        L.polyline(lineCoords, {
          color: '#ffffff',
          weight: 2,
          opacity: 0.8,
          dashArray: '3, 3'
        }).addTo(aiOverlayLayer);
      }
    }
  });

  if (showMarkersMode && map) {
    map.addLayer(markerClusterGroup);
  }
}

// =========================================================
// POPUP CONTENT
// =========================================================
function createPopupContent(feature) {
  const p = feature.properties;
  const riskColor = { 'Très élevé': '#ff2244', 'Élevé': '#ff8800', 'Modéré': '#ffcc00', 'Faible': '#00e676' };
  const color = p.statut === 'Légal' ? '#4488ff' : (riskColor[p.niveau_risque] || '#ff8800');
  const statusIcon = p.statut === 'Illégal' ? '⛔' : '✅';
  const isAI = p.source === 'Détection IA Sentinel-2';

  // Badge de probabilité pour les détections IA
  const probBadge = isAI ? `
    <div style="background:rgba(255,34,68,0.15);border:1px solid #ff2244;border-radius:8px;padding:8px;margin-bottom:10px;text-align:center">
      <div style="font-size:22px;font-weight:900;color:#ff2244;font-family:'Space Mono',monospace">
        ${Math.round((p.probabilite_puits || p.score_risque) * 100)}%
      </div>
      <div style="font-size:10px;color:#ff6688;margin-top:2px">Probabilité puits non déclaré</div>
    </div>` : '';

  // Signaux de détection (zone verte + panneau solaire)
  const signals = p.signaux_detection || [];
  const signalsBadges = signals.length > 0 ? `
    <div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:8px">
      ${p.green_anomaly ? '<span style="background:rgba(0,200,80,0.15);border:1px solid #00cc55;border-radius:4px;padding:2px 6px;font-size:10px;color:#00cc55">🌱 Zone verte</span>' : ''}
      ${p.solar_panel_detected ? '<span style="background:rgba(255,200,0,0.15);border:1px solid #ffcc00;border-radius:4px;padding:2px 6px;font-size:10px;color:#ffcc00">⚡ Panneau solaire</span>' : ''}
    </div>` : '';

  return `
    <div style="font-family:'Inter',sans-serif;color:#e8f4ff;min-width:260px">
      <div style="border-bottom:1px solid rgba(0,212,255,0.2);padding-bottom:10px;margin-bottom:10px">
        <div style="font-size:11px;color:#8aadcc;margin-bottom:2px">${p.source} · ${p.id}</div>
        <div style="font-size:16px;font-weight:700">${statusIcon} ${p.gouvernorat}</div>
        <div style="font-size:12px;color:${color};font-weight:600;margin-top:4px">⚠️ ${p.niveau_risque}</div>
      </div>
      ${probBadge}
      ${signalsBadges}
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:10px">
        <div style="text-align:center;background:rgba(0,212,255,0.06);border-radius:6px;padding:6px">
          <div style="font-size:15px;font-weight:800;color:#00aaff;font-family:'Space Mono',monospace">${(p.ndvi || 0).toFixed(3)}</div>
          <div style="font-size:10px;color:#4a6d8a">NDVI 🌱</div>
        </div>
        <div style="text-align:center;background:rgba(255,136,0,0.08);border-radius:6px;padding:6px">
          <div style="font-size:15px;font-weight:800;color:#ff8800;font-family:'Space Mono',monospace">${(p.spi || p.ndwi || 0).toFixed(3)}</div>
          <div style="font-size:10px;color:#4a6d8a">SPI ⚡</div>
        </div>
      </div>
      <div style="font-size:11px;color:#8aadcc;margin-bottom:4px">
        📅 Détecté le ${p.date_detection}
      </div>
      <div style="font-size:10px;color:#4a6d8a;margin-bottom:8px">📡 ${p.satellite}</div>
      <div style="text-align:center">
        <div style="background:rgba(0,212,255,0.1);border:1px solid rgba(0,212,255,0.3);border-radius:6px;padding:6px;font-size:11px;color:#00d4ff;cursor:pointer"
          onclick="openWellModal(${JSON.stringify(feature).replace(/"/g, '&quot;')})">
          📋 Détails complets
        </div>
      </div>
    </div>
  `;
}

// =========================================================
// HEATMAP LAYER
// =========================================================
function renderHeatmapLayer(features) {
  if (!map) return;

  const heatData = features
    .filter(f => f.properties.statut === 'Illégal')
    .map(f => {
      const [lng, lat] = f.geometry.coordinates;
      const intensity = f.properties.score_risque;
      return [lat, lng, intensity];
    });

  heatLayer = L.heatLayer(heatData, {
    radius: 35,
    blur: 25,
    maxZoom: 15,
    max: 1.0,
    gradient: {
      0.0: '#000033',
      0.2: '#0000ff',
      0.4: '#00aaff',
      0.6: '#ffcc00',
      0.8: '#ff8800',
      1.0: '#ff2244',
    }
  });
}

// =========================================================
// CONTROLS
// =========================================================
function setLayer(layerName) {
  if (!map) return;
  if (currentTileLayer) map.removeLayer(currentTileLayer);
  currentTileLayer = TILE_LAYERS[layerName];
  currentTileLayer.addTo(map);
  currentTileLayer.bringToBack();

  document.querySelectorAll('.layer-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.layer-btn').forEach(b => {
    if (b.textContent.toLowerCase().includes(layerName === 'satellite' ? '🛰️' : layerName === 'topo' ? '🗺️' : '🏙️')) {
      b.classList.add('active');
    }
  });
}

function toggleHeatmap() {
  if (!map || !heatLayer) return;
  showHeatmap = !showHeatmap;
  if (showHeatmap) {
    heatLayer.addTo(map);
  } else {
    map.removeLayer(heatLayer);
  }
  document.getElementById('btn-heatmap').classList.toggle('active', showHeatmap);
}

let is3DMode = false;
function toggle3DView() {
  if (!map) return;
  const container = document.getElementById('map');
  const btn = document.getElementById('btn-3d');

  is3DMode = !is3DMode;

  if (is3DMode) {
    setLayer('topo'); // Better for 3D Relief

    // CSS 3D Isometric Transform
    container.style.transition = "transform 1s cubic-bezier(0.25, 1, 0.5, 1), box-shadow 1s ease";
    container.style.transform = "perspective(1200px) rotateX(55deg) rotateZ(-25deg) scale(1.15)";
    container.style.transformOrigin = "50% 50%";
    container.style.boxShadow = "20px 40px 80px rgba(0, 0, 0, 0.8), -10px -10px 40px rgba(0,212,255,0.1)";
    container.style.borderRadius = "20px";
    container.style.zIndex = "10";

    btn.classList.add('active');
    btn.innerHTML = "🌍 Retour Vue 2D Normale";
  } else {
    container.style.transform = "none";
    container.style.boxShadow = "none";
    container.style.borderRadius = "0";

    btn.classList.remove('active');
    btn.innerHTML = "🧊 Vue 3D Topographique de l'Aquifère";
  }
}

function toggleMarkers() {
  if (!map) return;
  showMarkersMode = !showMarkersMode;
  if (showMarkersMode) {
    map.addLayer(markerClusterGroup);
  } else {
    map.removeLayer(markerClusterGroup);
  }
  document.getElementById('btn-markers').classList.toggle('active', showMarkersMode);
}

function toggleCluster() {
  // Trigger re-render with or without clustering
  document.getElementById('btn-cluster').classList.toggle('active');
}

let statusFilters = new Set(['Légal']); // default

function toggleStatus(status) {
  if (statusFilters.has(status)) {
    statusFilters.delete(status);
  } else {
    statusFilters.add(status);
  }
  document.getElementById(`btn-${status === 'Illégal' ? 'illegal' : 'legal'}`).classList.toggle('active', statusFilters.has(status));
  applyFilters();
}

// =========================================================
// FETCH WELLS FROM API
// =========================================================
async function fetchAndRenderWells(filters = {}) {
  try {
    const params = new URLSearchParams();
    if (filters.gouvernorat && filters.gouvernorat !== 'all') params.set('gouvernorat', filters.gouvernorat);
    if (filters.statut) params.set('statut', filters.statut);

    const resp = await fetch(`${MAP_API_BASE}/api/wells?${params}`);
    const geo = await resp.json();
    allFeatures = geo.features || [];
    window.WELLS_DATA = geo;

    if (!document.getElementById('filter-governorate').options.length > 1) {
      populateGovernorateFilter();
    }
    renderMarkers(allFeatures);
    renderHeatmapLayer(allFeatures);
    updateSidebarStats(allFeatures);

    // Update OSM badge
    const osmCount = allFeatures.filter(f => f.properties.source === 'OpenStreetMap').length;
    const osmBadge = document.getElementById('map-osm-badge');
    if (osmBadge) osmBadge.textContent = `📍 ${osmCount} puits OSM réels`;

    return allFeatures;
  } catch (e) {
    console.error('Map API error:', e);
    // Fallback to static data
    if (window.WELLS_DATA && window.WELLS_DATA.features) {
      allFeatures = window.WELLS_DATA.features;
      renderMarkers(allFeatures);
      renderHeatmapLayer(allFeatures);
      updateSidebarStats(allFeatures);
    }
    return allFeatures;
  }
}

function showMapLoading(show) {
  let el = document.getElementById('map-loading');
  if (!el) {
    el = document.createElement('div');
    el.id = 'map-loading';
    el.style.cssText = 'position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);z-index:2000;background:rgba(5,10,20,0.9);border:1px solid rgba(0,212,255,0.3);border-radius:12px;padding:20px 30px;color:#00d4ff;font-size:14px;font-weight:600;text-align:center;pointer-events:none;';
    el.innerHTML = '⏳ Chargement données OSM + Open-Meteo...<br><small style="color:#4a6d8a;font-weight:400">Connexion aux APIs en cours</small>';
    document.querySelector('.map-container').appendChild(el);
  }
  el.style.display = show ? 'block' : 'none';
}

// =========================================================
// FILTERS
// =========================================================
function applyFilters() {
  if (!map) return;

  const govFilter = document.getElementById('filter-governorate')?.value || 'all';
  const riskChecks = Array.from(document.querySelectorAll('.risk-check input[type="checkbox"]:checked')).map(cb => cb.value);

  // Filter locally (already have all data)
  const filtered = allFeatures.filter(f => {
    const p = f.properties;
    if (govFilter !== 'all' && p.gouvernorat !== govFilter) return false;
    if (!riskChecks.includes(p.niveau_risque)) return false;
    if (!statusFilters.has(p.statut)) return false;
    return true;
  });

  renderMarkers(filtered);
  if (showHeatmap) {
    if (heatLayer) map.removeLayer(heatLayer);
    renderHeatmapLayer(filtered);
    heatLayer.addTo(map);
  }
  updateSidebarStats(filtered);
}

function updateSidebarStats(features) {
  const illegal = features.filter(f => f.properties.statut === 'Illégal');
  const debit = illegal.reduce((s, f) => s + f.properties.debit_estime_m3_jour, 0);
  const avgRisk = illegal.length > 0
    ? illegal.reduce((s, f) => s + f.properties.score_risque, 0) / illegal.length
    : 0;

  safeSet('stat-visible', features.length);
  safeSet('stat-illegal', illegal.length);
  safeSet('stat-debit', `${Math.round(debit).toLocaleString('fr-FR')} m³/j`);
  safeSet('stat-risk', `${(avgRisk * 100).toFixed(0)}%`);

  // Mise à jour des compteurs sur les boutons de statut (basé sur le total chargé)
  if (allFeatures && allFeatures.length > 0) {
    const totalIllegal = allFeatures.filter(f => f.properties.statut === 'Illégal').length;
    const totalLegal = allFeatures.filter(f => f.properties.statut === 'Légal').length;
    const btnIllegal = document.getElementById('btn-illegal');
    const btnLegal = document.getElementById('btn-legal');
    if (btnIllegal) btnIllegal.innerHTML = `⛔ Illégaux <span style="font-size:11px;opacity:0.8;margin-left:4px">(${totalIllegal})</span>`;
    if (btnLegal) btnLegal.innerHTML = `✅ Légaux <span style="font-size:11px;opacity:0.8;margin-left:4px">(${totalLegal})</span>`;
  }
}

function safeSet(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

// =========================================================
// POPULATE GOVERNORATE FILTER
// =========================================================
function populateGovernorateFilter() {
  const select = document.getElementById('filter-governorate');
  if (!select || !allFeatures.length) return;

  const govs = [...new Set(allFeatures.map(f => f.properties.gouvernorat))].sort();
  govs.forEach(g => {
    const opt = document.createElement('option');
    opt.value = g;
    opt.textContent = g;
    select.appendChild(opt);
  });
}
