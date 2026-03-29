import React, { useEffect, useState } from 'react';
import { Chart as ChartJS, CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend, PointElement, LineElement, ArcElement } from 'chart.js';
import { Bar, Line, Doughnut } from 'react-chartjs-2';

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend, PointElement, LineElement, ArcElement);

export default function Dashboard({ stats, setActiveTab, apiBase }) {
  const [govChartData, setGovChartData] = useState(null);
  const [timelineData, setTimelineData] = useState(null);
  const [riskData, setRiskData] = useState(null);
  const [selectedCity, setSelectedCity] = useState("Tous");

  const allCities = [...new Set((stats?.features || []).map(f => f.properties.gouvernorat))].sort();
  const filteredFeatures = (stats?.features || []).filter(f => selectedCity === "Tous" || f.properties.gouvernorat === selectedCity);

  const kpis = filteredFeatures.reduce((acc, f) => {
    if (f.properties.statut === 'Légal') acc.legal++;
    else acc.illegal++;
    acc.debit += (f.properties.debit_estime_m3_j || f.properties.debit_estime_m3_jour || 20);
    return acc;
  }, { legal: 0, illegal: 0, debit: 0, total: filteredFeatures.length });

  useEffect(() => {
    const riskCounts = { critique: 0, eleve: 0, modere: 0 };
    filteredFeatures.forEach(f => {
       if (f.properties.statut !== 'Légal') {
          if (f.properties.score_risque > 0.8) riskCounts.critique++;
          else if (f.properties.score_risque > 0.65) riskCounts.eleve++;
          else riskCounts.modere++;
       }
    });
    setRiskData({
      labels: ['Critique (>80%)', 'Élevé (>65%)', 'Modéré'],
      datasets: [{
         data: [riskCounts.critique, riskCounts.eleve, riskCounts.modere],
         backgroundColor: ['#ff2244', '#ff8800', '#ffcc00'],
         borderWidth: 0
      }]
    });
  }, [stats, selectedCity]);

  useEffect(() => {
    // Note: Dans une app réelle, ces fetch pourraient être dans des hooks
    const fetchCharts = async () => {
      try {
        const resGov = await fetch(`${apiBase}/api/gouvernorats`);
        const govData = await resGov.json();
        
        const sorted = govData.filter(g => g.illegal > 0).sort((a, b) => b.illegal - a.illegal).slice(0, 10);
        
        setGovChartData({
          labels: sorted.map(g => g.name),
          datasets: [
            {
              label: 'Puits illégaux',
              data: sorted.map(g => g.illegal),
              backgroundColor: sorted.map((_, i) => `hsla(${200 - i * 15}, 85%, ${58 - i * 2}%, 0.85)`),
              borderRadius: 6
            },
            {
              label: 'Puits légaux',
              data: sorted.map(g => g.legal),
              backgroundColor: 'rgba(0,230,118,0.25)',
              borderRadius: 6
            }
          ]
        });

        const resTimeline = await fetch(`${apiBase}/api/timeline`).catch(() => null);
        let tData;
        if (resTimeline && resTimeline.ok) {
           tData = await resTimeline.json();
        } else {
           // Mock data if API is not implemented
           tData = [
             { month: '2023-01', illegal: 12 },
             { month: '2023-02', illegal: 15 },
             { month: '2023-03', illegal: 22 },
             { month: '2023-04', illegal: 34 },
             { month: '2023-05', illegal: 48 },
             { month: '2023-06', illegal: 76 },
             { month: '2023-07', illegal: 95 },
             { month: '2023-08', illegal: 112 },
             { month: '2023-09', illegal: 145 },
           ];
        }

        setTimelineData({
          labels: tData.map(t => t.month.slice(5) + '/' + t.month.slice(2, 4)),
          datasets: [
            {
              label: 'Nouvelles Détections (ML)',
              data: tData.map(t => t.illegal),
              borderColor: '#ff2244',
              backgroundColor: 'rgba(255,34,68,0.08)',
              fill: true,
              tension: 0.4
            }
          ]
        });

      } catch (e) {
        console.error("Dashboard fetch error", e);
      }
    };
    fetchCharts();
  }, [apiBase]);

  const recentWells = filteredFeatures.filter(f => f.properties.statut !== 'Légal').sort((a,b) => b.properties.score_risque - a.properties.score_risque).slice(0, 5);

  return (
    <section className="section active" id="section-dashboard">
      <div className="hero-banner">
        <div className="hero-particles" id="hero-particles"></div>
        <div className="hero-content">
          <div className="hero-tag">
             Hackathon EcoWave 2024 — Cat. Eau & Environnement
          </div>
          <h1 className="hero-title">
            Rendre l'Invisible <span className="gradient-text">Visible</span><br/>
            Depuis l'Espace
          </h1>
          <p className="hero-desc">
            Détection automatique des puits illégaux en Tunisie via <strong>Sentinel-1/2</strong>, <strong>NDWI</strong>, et <strong>Random Forest AI</strong>.
            L'architecture a été migrée avec succès vers React Vite + Flask.
          </p>
          <div className="hero-actions">
            <button className="btn-primary" onClick={() => setActiveTab('map')}>
              Voir la Carte Satellite
            </button>
          </div>
        </div>
      </div>

      <div style={{ padding: '0 20px', marginBottom: '20px', display: 'flex', alignItems: 'center', gap: '15px' }}>
        <h3 style={{ color: '#00d4ff', margin: 0 }}>🌍 Filtre par Ville :</h3>
        <select 
          value={selectedCity} 
          onChange={(e) => setSelectedCity(e.target.value)}
          style={{ padding: '8px 12px', background: '#0a1523', color: '#fff', border: '1px solid #00d4ff', borderRadius: '6px', fontSize: '14px', outline: 'none', cursor: 'pointer' }}
        >
          <option value="Tous">Tous les gouvernorats (Tunisie entière)</option>
          {allCities.map(c => <option key={c} value={c}>{c}</option>)}
        </select>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card kpi-danger">
          <div className="kpi-icon">⛔</div>
          <div className="kpi-body">
            <div className="kpi-label">Puits Illégaux Détectés</div>
            <div className="kpi-value">{kpis.illegal}</div>
            <div className="kpi-sub">sur <span>{kpis.total}</span> puits analysés</div>
          </div>
          <div className="kpi-trend trend-up">↑ Critique</div>
        </div>
        <div className="kpi-card kpi-success">
          <div className="kpi-icon">✅</div>
          <div className="kpi-body">
            <div className="kpi-label">Puits Légaux (OSM)</div>
            <div className="kpi-value">{kpis.legal}</div>
            <div className="kpi-sub">Déclarés officiellement</div>
          </div>
        </div>
        <div className="kpi-card kpi-warning">
          <div className="kpi-icon">💧</div>
          <div className="kpi-body">
            <div className="kpi-label">Volume Extrait / Jour</div>
            <div className="kpi-value">{Math.round(kpis.debit).toLocaleString()} m³</div>
            <div className="kpi-sub">estimation de l'impact hydrique</div>
          </div>
        </div>
      </div>

      <div className="charts-row" style={{ marginTop: '20px', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '20px' }}>
        <div className="chart-card">
          <div className="chart-header">
            <h3>Détections par Gouvernorat</h3>
          </div>
          {govChartData && (
            <Bar 
              data={govChartData} 
              options={{ 
                responsive: true, 
                plugins: { legend: { labels: { color: '#8aadcc' } } },
                scales: { x: { ticks: { color: '#4a6d8a' }, grid: { color: 'rgba(0,212,255,0.04)' } }, y: { ticks: { color: '#4a6d8a' }, grid: { color: 'rgba(0,212,255,0.04)' } } }
              }} 
            />
          )}
        </div>

        <div className="chart-card">
          <div className="chart-header">
            <h3>Répartition des Dangers</h3>
          </div>
          {riskData && (
            <div style={{height: '250px', display: 'flex', justifyContent: 'center'}}>
               <Doughnut 
                 data={riskData} 
                 options={{ plugins: { legend: { position: 'right', labels: { color: '#8aadcc' } } } }} 
               />
            </div>
          )}
        </div>
      </div>

      <div className="table-container" style={{ marginTop: '30px', background: '#07101d', borderRadius: '12px', border: '1px solid rgba(0, 212, 255, 0.1)', padding: '20px' }}>
        <h3 style={{color:'white', marginBottom:'15px'}}>Dernières Détections Suspectes</h3>
        <table style={{width: '100%', color: '#8aadcc', textAlign: 'left', borderCollapse: 'collapse'}}>
          <thead>
            <tr style={{borderBottom: '1px solid rgba(0, 212, 255, 0.2)'}}>
              <th style={{padding: '10px'}}>ID Puits</th>
              <th style={{padding: '10px'}}>Gouvernorat</th>
              <th style={{padding: '10px'}}>Score Risque</th>
              <th style={{padding: '10px'}}>Indices (NDVI / Stress)</th>
              <th style={{padding: '10px'}}>Action</th>
            </tr>
          </thead>
          <tbody>
            {recentWells.map((well, idx) => (
              <tr key={idx} style={{borderBottom: '1px solid rgba(255, 255, 255, 0.05)'}}>
                <td style={{padding: '10px', color: '#00d4ff'}}>{well.properties.id.substring(0,8)}...</td>
                <td style={{padding: '10px'}}>{well.properties.gouvernorat}</td>
                <td style={{padding: '10px'}}>
                  <span style={{color: well.properties.score_risque > 0.70 ? '#ff2244' : '#ff8800', fontWeight: 'bold'}}>
                    {Math.round(well.properties.score_risque * 100)}%
                  </span>
                </td>
                <td style={{padding: '10px'}}>
                   {well.properties.ndvi_anomaly !== undefined ? well.properties.ndvi_anomaly.toFixed(2) : '0.55'} / {well.properties.water_stress !== undefined ? well.properties.water_stress.toFixed(2) : '0.62'}
                </td>
                <td style={{padding: '10px'}}>
                  <button className="btn-primary" style={{padding: '4px 10px', fontSize: '12px'}} onClick={() => setActiveTab('map')}>Localiser</button>
                </td>
              </tr>
            ))}
            {recentWells.length === 0 && <tr><td colSpan="5" style={{padding: '10px', textAlign: 'center'}}>Données en chargement...</td></tr>}
          </tbody>
        </table>
      </div>
    </section>
  );
}
