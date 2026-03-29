import React, { useState, useEffect } from 'react';
import Dashboard from './components/Dashboard';
import MapContainer from './components/MapContainer';
import ChatBot from './components/ChatBot';
import './index.css';

// Constante globale (équivalent strict du comportement de dashboard.js)
const API_BASE = window.location.port === '5000' || import.meta.env.DEV ? 'http://localhost:5000' : '';

function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [stats, setStats] = useState(null);

  useEffect(() => {
    let interval;

    const fetchStats = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/stats`);
        const data = await res.json();
        // Aussi récupérer les features pour alimenter riskData du Dashboard
        const resW = await fetch(`${API_BASE}/api/wells`);
        const wData = await resW.json();
        data.features = wData.features || [];
        setStats(data);
        // Arrête le polling rapide dès que les données sont prêtes
        if (data.total_wells > 0) {
          clearInterval(interval);
          // Refresh toutes les 5 minutes ensuite
          interval = setInterval(fetchStats, 300000);
        }
      } catch (err) {
        console.error('Failed to fetch stats:', err);
      }
    };

    fetchStats();
    // Polling rapide toutes les 4s au démarrage
    interval = setInterval(fetchStats, 4000);
    return () => clearInterval(interval);
  }, []);

  return (
    <>
      <nav className="navbar" id="navbar">
        <div className="nav-brand">
          <div className="nav-logo">
            <svg width="32" height="32" viewBox="0 0 32 32" fill="none">
              <circle cx="16" cy="16" r="14" stroke="#00d4ff" strokeWidth="2" />
              <path d="M16 4 L16 28 M4 16 L28 16" stroke="#00d4ff" strokeWidth="1" opacity="0.4" />
              <circle cx="16" cy="16" r="5" fill="#00d4ff" opacity="0.8" />
              <path d="M10 10 Q16 6 22 10 Q26 16 22 22 Q16 26 10 22 Q6 16 10 10Z" stroke="#00d4ff" strokeWidth="1" fill="none" opacity="0.5" />
            </svg>
          </div>
          <div className="nav-title">
            <span className="brand-name">AquaWatch</span>
            <span className="brand-sub">Tunisia</span>
          </div>
        </div>

        <div className="nav-tabs">
          <button
            className={`nav-tab ${activeTab === 'dashboard' ? 'active' : ''}`}
            onClick={() => setActiveTab('dashboard')}
          >
            Dashboard
          </button>
          <button
            className={`nav-tab ${activeTab === 'map' ? 'active' : ''}`}
            onClick={() => setActiveTab('map')}
          >
            Carte Satellite
          </button>
        </div>

        <div className="nav-badge">
          <div className="pulse-dot"></div>
          <span>Live Satellite Feed</span>
        </div>
      </nav>

      {/* Rendu conditionnel des vues pour plus de performances en React */}
      {activeTab === 'dashboard' && <Dashboard stats={stats} setActiveTab={setActiveTab} apiBase={API_BASE} />}
      {activeTab === 'map' && <MapContainer apiBase={API_BASE} />}

      <ChatBot apiBase={API_BASE} />
    </>
  );
}

export default App;
