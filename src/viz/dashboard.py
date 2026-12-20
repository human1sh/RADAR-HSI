from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from src.config import load_config, resolve_path
from src.data.bhoonidhi import (
    BHOONIDHI_BASE_URL,
    BhoonidhiClient,
    discover_port_granules,
    resolve_bhoonidhi_credentials,
)
from src.data.port_resolver import list_registered_ports, resolve_port_aoi
from src.deploy.production import PortJobManager
from src.pipeline import stage_port_run
from src.radar.gfw_client import fetch_gfw_port_activity, resolve_gfw_token
from src.radar.live_ais import LiveAISStreamManager, resolve_aisstream_api_key


class PortActionRequest(BaseModel):
    city: str
    dry_run: bool = False
    cue_liss4: bool = False
    allow_nominatim: bool = True
    cleanup_raw: bool = True


def _load_cached_port_payload(cfg: Dict[str, Any], slug: str) -> Optional[Dict[str, Any]]:
    out_dir = resolve_path(cfg, cfg["paths"]["outputs_dir"]) / slug
    metrics_p = out_dir / "metrics.json"
    if not metrics_p.exists():
        return None
    metrics = json.loads(metrics_p.read_text(encoding="utf-8"))
    geo_dir = out_dir / "geojson"
    layers: Dict[str, Any] = {}
    for name in ("vessels", "dark_vessels", "spoof_alerts", "sts_clusters", "slicks", "liss4_cues"):
        gp = geo_dir / f"{name}.geojson"
        if gp.exists():
            layers[name] = json.loads(gp.read_text(encoding="utf-8"))
        else:
            layers[name] = {"type": "FeatureCollection", "features": []}
    brief_p = out_dir / "MARITIME_BRIEF.md"
    brief_md = brief_p.read_text(encoding="utf-8") if brief_p.exists() else ""
    return {
        "cached": True,
        "slug": slug,
        "metrics": metrics,
        "layers": layers,
        "brief_md": brief_md,
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RADAR-HSI v2.0 — Sovereign Maritime Command Center</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    :root {
      --bg: #070b12;
      --panel: #0e141f;
      --card: #141c2b;
      --border: #243047;
      --text: #e6edf3;
      --muted: #8b9bb4;
      --cyan: #38bdf8;
      --green: #3fb950;
      --red: #f85149;
      --amber: #d29922;
      --purple: #a371f7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; height: 100vh; overflow: hidden;
      background: var(--bg); color: var(--text);
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      display: grid;
      grid-template-rows: 52px 1fr;
    }
    header {
      background: #0b1019; border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between;
      padding: 0 18px;
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: 0.4px; }
    .brand-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--green); box-shadow: 0 0 10px var(--green); }
    .pill { font-size: 11px; padding: 3px 8px; border-radius: 999px; background: #162235; border: 1px solid var(--border); color: var(--cyan); }
    main {
      display: grid;
      grid-template-columns: 320px 1fr 340px;
      height: calc(100vh - 52px);
    }
    aside {
      background: var(--panel); border-right: 1px solid var(--border);
      padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
    }
    aside.right { border-right: none; border-left: 1px solid var(--border); }
    h3 { margin: 0 0 6px 0; font-size: 11px; text-transform: uppercase; letter-spacing: 0.9px; color: var(--muted); }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 8px; padding: 11px;
    }
    .input-row { display: flex; gap: 6px; }
    input[type="text"] {
      flex: 1; background: #0a0f18; border: 1px solid var(--border);
      color: var(--text); border-radius: 6px; padding: 8px 10px; font-size: 13px;
    }
    button {
      background: #1d4ed8; color: #fff; border: none; border-radius: 6px;
      padding: 8px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    button:hover { background: #2563eb; }
    button.sec { background: #1e293b; border: 1px solid var(--border); color: var(--text); }
    button.sec:hover { background: #283548; }
    button:disabled { opacity: 0.5; cursor: wait; }
    .btn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }
    .port-list { display: flex; flex-direction: column; gap: 6px; }
    .port-btn {
      text-align: left; background: #101725; border: 1px solid var(--border);
      padding: 8px 10px; border-radius: 6px; cursor: pointer; color: var(--text);
      transition: border-color 0.15s;
    }
    .port-btn:hover, .port-btn.active { border-color: var(--cyan); background: #162134; }
    .port-top { display: flex; justify-content: space-between; align-items: center; font-size: 13px; font-weight: 600; }
    .port-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
    .tag { font-size: 10px; padding: 1px 6px; border-radius: 4px; font-weight: 600; }
    .tag.mil { background: rgba(248,81,73,0.18); color: #ff7b72; }
    .tag.civmil { background: rgba(56,189,248,0.16); color: var(--cyan); }
    .tag.civ { background: rgba(63,185,80,0.16); color: var(--green); }
    .tag.cached { background: rgba(63,185,80,0.22); color: #7ee787; margin-left: 4px; }
    .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .kpi { background: #0c121d; border: 1px solid var(--border); border-radius: 6px; padding: 8px; }
    .kpi .val { font-size: 18px; font-weight: 700; }
    .kpi .lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; margin-top: 2px; }
    #map { width: 100%; height: 100%; background: #06090f; }
    .status-bar {
      font-size: 12px; color: var(--cyan); background: #0b1322;
      border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px;
      min-height: 36px; line-height: 1.4;
    }
    .cue-item {
      background: #0c121d; border: 1px solid var(--border); border-left: 3px solid var(--green);
      border-radius: 6px; padding: 8px; margin-bottom: 6px; cursor: pointer;
    }
    .cue-item:hover { border-color: var(--cyan); }
    pre.brief {
      white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, monospace;
      font-size: 11px; color: #c9d1d9; background: #0a0f18; padding: 10px;
      border-radius: 6px; border: 1px solid var(--border); max-height: 260px; overflow-y: auto;
      margin: 0;
    }
    label.chk { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); margin-top: 6px; cursor: pointer; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-dot"></div>
      <div>
        <div style="font-size:14px;font-weight:700;letter-spacing:0.3px">RADAR-HSI — Radar Anomaly, Dark-Vessel &amp; AIS Reconnaissance · Hyperspectral Sea Intelligence</div>
        <div style="font-size:11px;color:var(--muted);font-weight:500">East &amp; West Coast Civil &amp; Naval Maritime ISR Command Center</div>
      </div>
    </div>
    <button class="sec" onclick="resetIndiaOverview()">← All-India Overview</button>
  </header>

  <main>
    <aside>
      <div class="card">
        <h3>Target Any Indian Coastal City</h3>
        <div class="input-row">
          <input id="cityInput" type="text" placeholder="e.g. Visakhapatnam, Goa, Karwar..." value="Mumbai" />
        </div>
        <label class="chk"><input id="dryRunChk" type="checkbox" /> Offline dry-run (instant synthetic verification)</label>
        <div class="btn-grid">
          <button id="btnRun" title="Download/load ISRO EOS-04 SAR + EOS-06 OCM-3 and run C++17 vessel, STS, slick & LISS-4 cue detection" onclick="runSelectedPort()">Run Pipeline</button>
          <button id="btnDiscover" class="sec" title="Fast metadata-only check of available Online='Y' ISRO satellite passes on Bhoonidhi" onclick="discoverStac()">Live STAC Check</button>
        </div>
        <button id="btnGfw" class="sec" style="width:100%;margin-top:6px;border-color:#2dd4bf;color:#2dd4bf" title="Fetch real 180-day Global Fishing Watch port visits (+), offshore STS encounters (-), and loitering (-)" onclick="loadGfwActivity()">Load Real GFW Ship Activity (+/-)</button>
      </div>

      <div id="statusBar" class="status-bar">Ready. Select a port or enter any Indian coastal city.</div>

      <div class="card">
        <h3>Registered Sovereign Ports (East / West / ANC)</h3>
        <div id="portList" class="port-list"></div>
      </div>
    </aside>

    <div id="map"></div>

    <aside class="right">
      <div class="card">
        <h3 id="activeTitle">Active Port Telemetry</h3>
        <div class="kpi-grid">
          <div class="kpi"><div id="kVessels" class="val" style="color:var(--cyan)">—</div><div class="lbl">Verified Hulls</div></div>
          <div class="kpi"><div id="kDark" class="val" style="color:var(--red)">—</div><div class="lbl">Dark Vessels</div></div>
          <div class="kpi"><div id="kSts" class="val" style="color:#ff7b72">—</div><div class="lbl">Offshore STS Pairs</div></div>
          <div class="kpi"><div id="kSpoof" class="val" style="color:var(--amber)">—</div><div class="lbl">AIS Spoof Alerts</div></div>
          <div class="kpi"><div id="kSavings" class="val" style="color:var(--green)">—</div><div class="lbl">LISS-4 Area Saved</div></div>
          <div class="kpi"><div id="kSpeedup" class="val" style="color:var(--purple)">—</div><div class="lbl">C++17 CFAR Speedup</div></div>
        </div>
      </div>

      <div class="card">
        <h3>Sovereign LISS-4 (5.8 m) Tip-and-Cue Queue</h3>
        <div id="cueList" style="font-size:12px;color:var(--muted)">Click any port on the India map or left panel to inspect priority optical tasking chips.</div>
      </div>
    </aside>
  </main>

  <script>
    const map = L.map('map').setView([16.5, 80.5], 5);
    const esriDark = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
      attribution: 'Tiles &copy; Esri | Sovereign ISRO EOS-04 / EOS-06 / LISS-4',
      maxZoom: 16
    }).addTo(map);
    const esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
      attribution: 'Tiles &copy; Esri | Sovereign ISRO EOS-04 / EOS-06 / LISS-4',
      maxZoom: 18
    });
    const osmBase = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap | Sovereign ISRO EOS-04 / EOS-06 / LISS-4',
      maxZoom: 18
    });
    L.control.layers({ 'Dark Tactical (Esri)': esriDark, 'Satellite Imagery (Esri)': esriSat, 'OpenStreetMap': osmBase }, null, { position: 'bottomright' }).addTo(map);

    // Offline-resilient Indian coastline vector outline
    L.polyline([
      [22.24,68.96],[22.98,70.22],[20.90,70.80],[18.95,72.83],[16.99,73.30],[15.40,73.81],
      [14.81,74.12],[12.91,74.82],[11.25,75.78],[9.96,76.26],[8.48,76.95],[8.08,77.55],
      [8.76,78.15],[10.76,79.84],[11.93,79.83],[13.08,80.29],[14.44,80.15],[16.96,82.24],
      [17.69,83.30],[19.26,84.90],[20.26,86.67],[20.80,87.02],[22.02,88.07]
    ], { color: '#475569', weight: 1.5, opacity: 0.7 }).addTo(map);

    const overviewGroup = L.layerGroup().addTo(map);
    const activeGroup = L.layerGroup().addTo(map);
    const liveAisGroup = L.layerGroup().addTo(map);
    const gfwGroup = L.layerGroup().addTo(map);
    let portsCache = [];

    function setStatus(msg, isErr = false) {
      const el = document.getElementById('statusBar');
      el.style.color = isErr ? '#f85149' : '#38bdf8';
      el.textContent = msg;
    }

    function roleTag(pt) {
      if (pt === 'military') return '<span class="tag mil">NAVAL</span>';
      if (pt === 'civil_military') return '<span class="tag civmil">CIVIL+NAVAL</span>';
      return '<span class="tag civ">CIVIL</span>';
    }

    async function initPorts() {
      const res = await fetch('/api/ports');
      const data = await res.json();
      portsCache = data.ports;
      const list = document.getElementById('portList');
      list.innerHTML = '';
      overviewGroup.clearLayers();

      for (const p of portsCache) {
        const btn = document.createElement('button');
        btn.className = 'port-btn';
        btn.id = 'pbtn-' + p.slug;
        btn.innerHTML = `
          <div class="port-top">
            <span>${p.label.split('/')[0].trim()}</span>
            <span>${roleTag(p.port_type)}${p.cached ? '<span class="tag cached">READY</span>' : ''}</span>
          </div>
          <div class="port-sub">${p.coast.toUpperCase()} · ${p.command} · EPSG:${p.utm_epsg}</div>
        `;
        btn.onclick = () => selectPort(p);
        list.appendChild(btn);

        const col = p.port_type === 'military' ? '#f85149' : (p.port_type === 'civil_military' ? '#38bdf8' : '#3fb950');
        const b = [[p.bbox[1], p.bbox[0]], [p.bbox[3], p.bbox[2]]];
        const shortLbl = p.label.split('/')[0].trim();
        L.rectangle(b, { color: col, weight: 1.8, fillOpacity: 0.14, dashArray: '5,4' })
          .bindTooltip(`${shortLbl} (${p.coast.toUpperCase()} · ${p.cached ? 'Cached' : 'Live STAC'})`, {
            permanent: true, direction: 'top', opacity: 0.92
          })
          .on('click', () => selectPort(p))
          .addTo(overviewGroup);
      }
      resetIndiaOverview();
    }

    function resetIndiaOverview() {
      document.querySelectorAll('.port-btn').forEach(b => b.classList.remove('active'));
      activeGroup.clearLayers();
      gfwGroup.clearLayers();
      map.setView([15.8, 81.2], 5);
      document.getElementById('activeTitle').textContent = 'All-India Maritime Overview';
      ['kVessels','kDark','kSts','kSpoof','kSavings','kSpeedup'].forEach(id => {
        document.getElementById(id).textContent = '—';
      });
      document.getElementById('cueList').textContent = 'Click any port box on the India map (or left panel) to enter that port corridor.';
      setStatus('All-India Overview: click any East/West Coast or Andaman port corridor to enter.');
    }

    async function selectPort(p) {
      document.querySelectorAll('.port-btn').forEach(b => b.classList.remove('active'));
      const btn = document.getElementById('pbtn-' + p.slug);
      if (btn) btn.classList.add('active');
      document.getElementById('cityInput').value = p.slug.replace('_arabian_sea', '').replace('_malacca', '');
      map.fitBounds([[p.bbox[1], p.bbox[0]], [p.bbox[3], p.bbox[2]]], { padding: [30, 30] });

      if (p.cached) {
        setStatus(`Loading cached tactical intelligence for ${p.label}...`);
        const res = await fetch('/api/port/' + encodeURIComponent(p.slug) + '/status');
        if (res.ok) {
          const payload = await res.json();
          renderPayload(payload);
          setStatus(`Loaded live verified intelligence for ${p.label}.`);
        }
      } else {
        setStatus(`${p.label} selected. Click "Live STAC Check" to inspect ISRO granules or "Run Pipeline" to execute.`);
      }
    }

    function renderPayload(payload) {
      const m = payload.metrics;
      const layers = payload.layers;
      const p = m.port || {};
      document.getElementById('activeTitle').textContent = p.label || payload.slug;
      document.getElementById('kVessels').textContent = m.verified_vessels ?? '—';
      document.getElementById('kDark').textContent = m.dark_vessels ?? '—';
      document.getElementById('kSts').textContent = m.sts_clusters ?? '—';
      document.getElementById('kSpoof').textContent = m.ais_spoof_alerts ?? '—';
      document.getElementById('kSavings').textContent = m.liss4_tip_and_cue ? (m.liss4_tip_and_cue.area_savings_all_pct + '%') : '—';
      document.getElementById('kSpeedup').textContent = m.cpp17_benchmark ? (m.cpp17_benchmark.cfar_speedup_x + '×') : '—';

      activeGroup.clearLayers();
      if (p.bbox) {
        const bounds = [[p.bbox[1], p.bbox[0]], [p.bbox[3], p.bbox[2]]];
        L.rectangle(bounds, { color: '#58a6ff', weight: 2, fillOpacity: 0.03 }).addTo(activeGroup);
        map.fitBounds(bounds, { padding: [30, 30] });
      }

      const addPts = (fc, color, r) => {
        if (!fc || !fc.features) return;
        L.geoJSON(fc, {
          pointToLayer: (f, ll) => L.circleMarker(ll, { radius: r, color, fillColor: color, fillOpacity: 0.85, weight: 1.2 }),
          onEachFeature: (f, l) => l.bindPopup('<pre style="margin:0;font-size:11px;max-width:260px;overflow:auto">' + JSON.stringify(f.properties, null, 2) + '</pre>')
        }).addTo(activeGroup);
      };
      addPts(layers.vessels, '#38bdf8', 4);
      addPts(layers.dark_vessels, '#f85149', 6);
      addPts(layers.spoof_alerts, '#d29922', 6);
      addPts(layers.sts_clusters, '#ff7b72', 8);
      addPts(layers.slicks, '#a371f7', 7);

      const cueDiv = document.getElementById('cueList');
      cueDiv.innerHTML = '';
      if (layers.liss4_cues && layers.liss4_cues.features.length > 0) {
        const cueLayer = L.geoJSON(layers.liss4_cues, {
          style: { color: '#3fb950', weight: 2, fillOpacity: 0.14 },
          onEachFeature: (f, l) => l.bindPopup(`<b>LISS-4 Cue #${f.properties.rank}</b><br/>${f.properties.reasons}`)
        }).addTo(activeGroup);

        for (const f of layers.liss4_cues.features) {
          const item = document.createElement('div');
          item.className = 'cue-item';
          item.innerHTML = `
            <div style="display:flex;justify-content:space-between;font-size:12px;font-weight:700;color:#7ee787">
              <span>Cue #${f.properties.rank} · ${f.properties.primary_kind}</span>
              <span>Score ${f.properties.priority_score}</span>
            </div>
            <div style="font-size:11px;color:#c9d1d9;margin-top:3px">${f.properties.reasons}</div>
          `;
          item.onclick = () => {
            const ring = f.geometry.coordinates[0];
            const lats = ring.map(pt => pt[1]), lons = ring.map(pt => pt[0]);
            map.fitBounds([[Math.min(...lats), Math.min(...lons)], [Math.max(...lats), Math.max(...lons)]], { padding: [80, 80] });
          };
          cueDiv.appendChild(item);
        }
      } else {
        cueDiv.textContent = 'No high-priority STS / dark-vessel / slick cues flagged in this scene.';
      }
    }

    async function discoverStac() {
      const city = document.getElementById('cityInput').value.trim();
      if (!city) return;
      const b1 = document.getElementById('btnDiscover');
      b1.disabled = true;
      setStatus(`Querying live ISRO Bhoonidhi STAC for "${city}"...`);
      try {
        const res = await fetch('/api/discover', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ city })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Discovery failed');
        const p = data.port;
        map.fitBounds([[p.bbox[1], p.bbox[0]], [p.bbox[3], p.bbox[2]]], { padding: [30, 30] });
        setStatus(`Live Bhoonidhi STAC [${p.label}]: mode=${data.discovery.mode}, SAR=${data.discovery.counts.sar_online}, OCM-RRS=${data.discovery.counts.ocm_rrs_online}, CHL=${data.discovery.counts.ocm_chl_online}, TSM=${data.discovery.counts.ocm_tsm_online}`);
      } catch (e) {
        setStatus('Error: ' + e.message, true);
      } finally {
        b1.disabled = false;
      }
    }

    async function runSelectedPort() {
      const city = document.getElementById('cityInput').value.trim();
      const dry_run = document.getElementById('dryRunChk').checked;
      if (!city) return;
      const b1 = document.getElementById('btnRun');
      b1.disabled = true;
      setStatus(`Queued async job for "${city}" (${dry_run ? 'offline dry-run' : 'latest sovereign ISRO overpass'})...`);
      try {
        const sub = await fetch('/api/jobs/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ city, dry_run })
        });
        const job = await sub.json();
        if (!sub.ok) throw new Error(job.detail || 'Job submission failed');
        setStatus(`Job ${job.job_id} running for "${city}"... (polling status)`);

        while (true) {
          await new Promise(r => setTimeout(r, 1500));
          const stRes = await fetch('/api/jobs/' + encodeURIComponent(job.job_id));
          const st = await stRes.json();
          if (st.status === 'succeeded') {
            const pRes = await fetch('/api/port/' + encodeURIComponent(st.result_slug) + '/status');
            const payload = await pRes.json();
            renderPayload(payload);
            setStatus(`Completed RADAR-HSI v2.0 for ${payload.metrics.port.label} in ${st.elapsed_s}s.`);
            initPorts();
            break;
          }
          if (st.status === 'failed') {
            throw new Error(st.error || 'Background job failed');
          }
        }
      } catch (e) {
        setStatus('Error: ' + e.message, true);
      } finally {
        b1.disabled = false;
      }
    }

    async function loadGfwActivity() {
      const city = document.getElementById('cityInput').value.trim();
      if (!city) return;
      const btn = document.getElementById('btnGfw');
      btn.disabled = true;
      setStatus(`Fetching REAL Global Fishing Watch v3 ship activity (+/-) for "${city}"...`);
      try {
        const res = await fetch('/api/gfw-activity', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ city })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'GFW query failed');
        const p = data.port;
        const g = data.gfw;
        map.fitBounds([[p.bbox[1], p.bbox[0]], [p.bbox[3], p.bbox[2]]], { padding: [30, 30] });
        gfwGroup.clearLayers();

        const addGfw = (fc, color, r) => {
          if (!fc || !fc.features) return;
          L.geoJSON(fc, {
            pointToLayer: (f, ll) => L.circleMarker(ll, { radius: r, color, fillColor: color, fillOpacity: 0.85, weight: 1.3 }),
            onEachFeature: (f, l) => l.bindPopup('<pre style="margin:0;font-size:11px;max-width:280px;overflow:auto">' + JSON.stringify(f.properties, null, 2) + '</pre>')
          }).addTo(gfwGroup);
        };
        // Positive white shipping (teal) vs. Negative encounters/loitering/AIS-gaps (coral/amber/red)
        addGfw(g.layers.port_visits, '#2dd4bf', 4);
        addGfw(g.layers.loitering, '#f59e0b', 5);
        addGfw(g.layers.encounters, '#fb7185', 7);
        addGfw(g.layers.ais_gaps, '#ef4444', 7);

        setStatus(`Loaded REAL GFW v3 activity [${p.label}]: +${g.totals.port_visits} port visits, -${g.totals.encounters} STS encounters, -${g.totals.loitering} loitering, -${g.totals.ais_gaps} AIS gaps.`);
      } catch (e) {
        setStatus('GFW Error: ' + e.message, true);
      } finally {
        btn.disabled = false;
      }
    }

    async function pollLiveAis() {
      try {
        const res = await fetch('/api/live-ais');
        if (!res.ok) return;
        const d = await res.json();
        if (!d.configured) return;

        liveAisGroup.clearLayers();
        const addLive = (fc, color, r) => {
          if (!fc || !fc.features) return;
          L.geoJSON(fc, {
            pointToLayer: (f, ll) => L.circleMarker(ll, { radius: r, color, fillColor: color, fillOpacity: 0.9, weight: 1.5 }),
            onEachFeature: (f, l) => l.bindPopup('<pre style="margin:0;font-size:11px">' + JSON.stringify(f.properties, null, 2) + '</pre>')
          }).addTo(liveAisGroup);
        };
        addLive(d.layers.live_ships, '#2dd4bf', 4);
        addLive(d.layers.live_spoofs, '#f59e0b', 7);
        addLive(d.layers.live_sts, '#fb7185', 8);
      } catch (e) {}
    }

    initPorts();
    pollLiveAis();
    setInterval(pollLiveAis, 5000);
  </script>
</body>
</html>
"""


def create_dashboard_app(config_path: str = "configs/default.yaml") -> FastAPI:
    cfg = load_config(config_path)
    app = FastAPI(title="RADAR-HSI v2.0 Sovereign Maritime Command Center", version="2.0.0")
    root = Path(cfg["_project_root"])
    ais_mgr = LiveAISStreamManager(
        api_key=resolve_aisstream_api_key(project_root=root),
        db_path=resolve_path(cfg, cfg["paths"]["data_processed"]) / "live_ais_buffer.sqlite",
    )
    if ais_mgr.api_key:
        ais_mgr.start()
    job_mgr = PortJobManager()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/healthz")
    def healthz() -> Dict[str, Any]:
        return {"status": "ok", "service": "radar-hsi-v2"}

    @app.get("/readyz")
    def readyz() -> Dict[str, Any]:
        cpp_bin = root / "cpp" / "build" / "radar_hsi_engine"
        ports = list_registered_ports()
        ready = len(ports) >= 1
        return {
            "ready": ready,
            "cpp17_engine_present": cpp_bin.exists(),
            "registered_ports": len(ports),
            "gfw_token_configured": bool(resolve_gfw_token(project_root=root)),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        out_root = resolve_path(cfg, cfg["paths"]["outputs_dir"])
        cached_count = 0
        total_vessels = 0
        for p in list_registered_ports():
            mp = out_root / p.slug / "metrics.json"
            if mp.exists():
                cached_count += 1
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    total_vessels += int(m.get("verified_vessels") or 0)
                except Exception:
                    pass
        lines = [
            "# HELP radar_hsi_ports_cached Number of Indian ports with cached tactical outputs",
            "# TYPE radar_hsi_ports_cached gauge",
            f"radar_hsi_ports_cached {cached_count}",
            "# HELP radar_hsi_vessels_detected_total Total verified EOS-04 SAR vessels across cached ports",
            "# TYPE radar_hsi_vessels_detected_total gauge",
            f"radar_hsi_vessels_detected_total {total_vessels}",
            "# HELP radar_hsi_jobs_submitted_total Total async port jobs submitted",
            "# TYPE radar_hsi_jobs_submitted_total counter",
            f"radar_hsi_jobs_submitted_total {job_mgr.total_submitted}",
            "# HELP radar_hsi_jobs_succeeded_total Total async port jobs succeeded",
            "# TYPE radar_hsi_jobs_succeeded_total counter",
            f"radar_hsi_jobs_succeeded_total {job_mgr.total_succeeded}",
            "# HELP radar_hsi_jobs_failed_total Total async port jobs failed",
            "# TYPE radar_hsi_jobs_failed_total counter",
            f"radar_hsi_jobs_failed_total {job_mgr.total_failed}",
        ]
        return "\n".join(lines) + "\n"

    @app.post("/api/jobs/run")
    def api_jobs_run(req: PortActionRequest) -> Dict[str, Any]:
        # Validate port synchronously so invalid/inland cities return HTTP 400 immediately
        try:
            resolve_port_aoi(req.city, allow_nominatim=req.allow_nominatim)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        return job_mgr.submit(
            city=req.city,
            fn=lambda: stage_port_run(
                cfg,
                city_or_port=req.city,
                cue_liss4=req.cue_liss4,
                allow_nominatim=req.allow_nominatim,
                dry_run_synthetic=req.dry_run,
                use_latest=True,
                cleanup_raw=req.cleanup_raw,
            ),
            dry_run=req.dry_run,
            cleanup_raw=req.cleanup_raw,
        )

    @app.get("/api/jobs")
    def api_jobs_list() -> Dict[str, Any]:
        return {"jobs": job_mgr.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def api_job_status(job_id: str) -> Dict[str, Any]:
        rec = job_mgr.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return rec

    @app.get("/api/live-ais")
    def api_live_ais(
        west: Optional[float] = None,
        south: Optional[float] = None,
        east: Optional[float] = None,
        north: Optional[float] = None,
    ) -> Dict[str, Any]:
        bbox = (west, south, east, north) if None not in (west, south, east, north) else None
        return ais_mgr.get_snapshot(bbox=bbox)

    @app.get("/api/ports")
    def api_ports() -> Dict[str, Any]:
        out_root = resolve_path(cfg, cfg["paths"]["outputs_dir"])
        ports = []
        for p in list_registered_ports():
            d = p.to_dict()
            d["cached"] = (out_root / p.slug / "metrics.json").exists()
            ports.append(d)
        return {"ports": ports}

    @app.get("/api/port/{slug}/status")
    def api_port_status(slug: str) -> Dict[str, Any]:
        payload = _load_cached_port_payload(cfg, slug)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"No cached outputs found for port '{slug}'.")
        return payload

    @app.post("/api/gfw-activity")
    def api_gfw_activity(req: PortActionRequest) -> Dict[str, Any]:
        token = resolve_gfw_token(project_root=root)
        if not token:
            raise HTTPException(
                status_code=400,
                detail="GFW_API_TOKEN not set in 8_RADAR-HSI/.env. Create a free token at https://globalfishingwatch.org/our-apis/tokens",
            )
        try:
            port = resolve_port_aoi(req.city, allow_nominatim=req.allow_nominatim)
            gfw = fetch_gfw_port_activity(port.bbox, token=token, days_back=180, limit_per_layer=50)
            return {"port": port.to_dict(), "gfw": gfw}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=502, detail=str(e)) from e

    @app.post("/api/discover")
    def api_discover(req: PortActionRequest) -> Dict[str, Any]:
        try:
            port = resolve_port_aoi(req.city, allow_nominatim=req.allow_nominatim)
            uid, pwd = resolve_bhoonidhi_credentials(project_root=Path(cfg["_project_root"]))
            bcfg = cfg.get("bhoonidhi", {})
            client = BhoonidhiClient(
                uid,
                pwd,
                base_url=bcfg.get("base_url", BHOONIDHI_BASE_URL),
                request_delay_sec=float(bcfg.get("request_delay_sec", 6.5)),
            )
            disc = discover_port_granules(client, port.bbox, include_liss4=req.cue_liss4)
            return {"port": port.to_dict(), "discovery": disc}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=502, detail=str(e)) from e

    @app.post("/api/run")
    def api_run(req: PortActionRequest) -> Dict[str, Any]:
        try:
            metrics = stage_port_run(
                cfg,
                city_or_port=req.city,
                cue_liss4=req.cue_liss4,
                allow_nominatim=req.allow_nominatim,
                dry_run_synthetic=req.dry_run,
            )
            slug = metrics["port"]["slug"]
            payload = _load_cached_port_payload(cfg, slug)
            if payload is None:
                raise RuntimeError("Pipeline completed but output payload was not found.")
            return payload
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

    return app
